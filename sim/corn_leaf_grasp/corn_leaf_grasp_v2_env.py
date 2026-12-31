"""Corn Leaf Grasp v2 Environment: absolute EE-pose actions at 30 Hz, wrist + scene cameras."""
from __future__ import annotations

import numpy as np
import torch
from collections.abc import Sequence
from pxr import Sdf, Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.controllers import DifferentialIKController
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor, ContactSensorCfg, TiledCamera
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import (
    combine_frame_transforms,
    normalize,
    quat_apply,
    quat_apply_inverse,
    quat_from_euler_xyz,
    quat_unique,
    sample_uniform,
    subtract_frame_transforms,
)

from .corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg


class CornLeafGraspV2Env(DirectRLEnv):
    cfg: CornLeafGraspV2EnvCfg

    # Task definition (2026-12-03): each reset picks one instruction at random; the target is the lowest (or highest)
    # reachable bending leaf. Index 0 = lowest, 1 = highest.
    # Wording changed 2026-12-08 (Aarya): "reachable" dropped (not visible in the images), plain location words added.
    # Was ("grasp the lowest reachable leaf", "grasp the highest reachable leaf"). Scripts match on "lowest"/"highest".
    INSTRUCTIONS = ("grasp the lowest leaf, near the bottom of the plant", "grasp the highest leaf, near the top of the plant")

    def __init__(self, cfg: CornLeafGraspV2EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Print body names once so the EE / arm-base names in the cfg can be checked
        print("[V2] robot bodies:", self.robot.body_names)
        print(f"[V2] plant: {self.corn_plant.num_bodies} bodies, {self.corn_plant.num_joints} joint DOFs:",
              self.corn_plant.joint_names[:6], "...")

        # Joint and body indices
        self._arm_joint_ids, _ = self.robot.find_joints(["kinova_arm_joint_[1-6]"])
        self._finger_joint_ids, _ = self.robot.find_joints([
            "kinova_arm_left_finger_bottom_joint",
            "kinova_arm_right_finger_bottom_joint",
        ])
        self._ee_body_id = self.robot.find_bodies(self.cfg.ee_body_name)[0][0]
        self._base_body_id = self.robot.find_bodies(self.cfg.arm_base_body_name)[0][0]
        self._base_offset = torch.tensor(self.cfg.arm_base_offset, device=self.device).repeat(self.num_envs, 1)

        # PhysX Jacobians skip the root body when the base is fixed
        if self.robot.is_fixed_base:
            self._ee_jacobi_idx = self._ee_body_id - 1
        else:
            self._ee_jacobi_idx = self._ee_body_id

        # Differential IK controller (works in world frame here)
        self._ik = DifferentialIKController(self.cfg.ik, num_envs=self.num_envs, device=self.device)

        # Optional real arm joint limits (cfg arm_joint_limits_deg); the IK targets are clamped to the soft limits,
        # which Isaac Lab recomputes from these
        if self.cfg.arm_joint_limits_deg is not None:
            lim = torch.deg2rad(torch.tensor(self.cfg.arm_joint_limits_deg, device=self.device))
            limits = torch.stack([-lim, lim], dim=-1).repeat(self.num_envs, 1, 1)
            self.robot.write_joint_position_limit_to_sim(limits, joint_ids=self._arm_joint_ids)

        # Gripper: finger targets for open (0) and closed (1)
        self._gripper_open = torch.tensor(self.cfg.gripper_open, device=self.device)
        self._gripper_closed = torch.tensor(self.cfg.gripper_closed, device=self.device)
        # Finger targets at the start gripper command (half open, cfg gripper_start)
        self._finger_start = self._gripper_open + self.cfg.gripper_start * (self._gripper_closed - self._gripper_open)
        self._finger_targets = self._finger_start.repeat(self.num_envs, 1)

        # Last joint targets sent to the robot (6 arm + 2 fingers), kept for logging
        self._joint_pos_targets = self.robot.data.default_joint_pos[:, self._arm_joint_ids + self._finger_joint_ids].clone()

        # Bending leaves (found in _setup_scene): mid-blade point, length direction and surface normal, in the plant
        # frame at rest, from the middle segment's mesh (see _leaf_frames)
        mids, lens, nrms = self._leaf_frames()
        self._leaf_mid_local = mids          # (L, 3)
        self._leaf_len_local = lens          # (L, 3)
        self._leaf_nrm_local = nrms          # (L, 3)

        # Live leaf geometry for the success check. Each leaf segment body (Leaf_XXX_s0/s1/s2) carries points
        # sampled over its blade surface, and s1 also carries the mid-blade point; all are stored in the body's own
        # frame (from the USD, at rest) and moved with the body every step (see target_leaf_points_w).
        names = [f"{n}_s{k}" for n in self.LEAF_NAMES for k in range(3)]
        n_leaves = len(self.LEAF_NAMES)
        self._leaf_seg_ids = torch.tensor(
            self.corn_plant.find_bodies(names, preserve_order=True)[0], device=self.device
        ).reshape(n_leaves, 3)                                                   # (L, 3) body index per segment
        seg_pts, mid_s1 = self._leaf_points_in_bodies(mids, self.cfg.leaf_points_per_segment)
        self._leaf_seg_pts = seg_pts                                              # (L, 3, P, 3) in segment frames
        self._leaf_mid_s1 = mid_s1                                                # (L, 3) in the s1 frame
        self._finger_box_center = torch.tensor(self.cfg.finger_box_center, device=self.device)
        self._finger_box_half = torch.tensor(self.cfg.finger_box_half, device=self.device)

        # Per-env target leaf, its mid-blade point (world), and the language instruction
        self._leaf_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._target_leaf_world = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_reachable = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._instr_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.instructions = [self.INSTRUCTIONS[0]] * self.num_envs
        # Candidate target leaves per env, best first for its instruction (reachable ones only), see target_candidates
        self._leaf_order = [[] for _ in range(self.num_envs)]

        # Success bookkeeping: last gripper command, steps the grasp has been held, and the latest contact readout
        self._gripper_cmd = torch.zeros(self.num_envs, device=self.device)
        self._hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.grasp_info = {}
        # Envs whose physics blew up (non-finite arm state); they are ended as a time-out and reset
        self._physics_broken = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Point the scene camera at the plant (eye/target are env-local, add env origins)
        eye = torch.tensor(self.cfg.scene_camera_eye, device=self.device)
        target = torch.tensor(self.cfg.scene_camera_target, device=self.device)
        self.scene_camera.set_world_poses_from_view(
            self.scene.env_origins + eye, self.scene.env_origins + target
        )

    # ------------------------------------------------------------------
    # Scene
    # ------------------------------------------------------------------
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.corn_plant = Articulation(self.cfg.corn_plant)
        self.wrist_camera = TiledCamera(self.cfg.wrist_camera)
        self.scene_camera = TiledCamera(self.cfg.scene_camera)

        # Bending leaves = plant bodies named Leaf_XXX_s0 (read from the spawned plant in env 0)
        plant_prim = self.sim.stage.GetPrimAtPath("/World/envs/env_0/CornPlant")
        self.LEAF_NAMES = sorted(c.GetName()[:-3] for c in plant_prim.GetChildren() if c.GetName().endswith("_s0"))

        # Contact sensors. Isaac Lab reports filtered contacts for one sensor body per sensor, so one sensor per
        # finger link. Each filters against every leaf segment (index = leaf * 3 + segment) and then the stalk.
        plant_ns = "/World/envs/env_.*/CornPlant"
        self._contact_filters = [f"{plant_ns}/{n}_s{k}" for n in self.LEAF_NAMES for k in range(3)] + [f"{plant_ns}/stalk"]
        self._stalk_filter = len(self._contact_filters) - 1
        self.finger_contacts = {}
        for link in ["left_finger_prox", "left_finger_dist", "right_finger_prox", "right_finger_dist"]:
            sensor = ContactSensor(ContactSensorCfg(
                prim_path=f"/World/envs/env_.*/Robot/pagbot/kinova_arm_{link}_link",
                filter_prim_paths_expr=self._contact_filters,
            ))
            self.finger_contacts[link] = sensor
            self.scene.sensors[f"contact_{link}"] = sensor
        # The gripper body itself touching the stalk also counts as stalk contact
        self.ee_stalk_contact = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot/pagbot/kinova_arm_end_effector_link",
            filter_prim_paths_expr=[f"{plant_ns}/stalk"],
        ))
        self.scene.sensors["contact_ee_stalk"] = self.ee_stalk_contact

        # D435 body (visual only, no collision), 90 x 25 x 25 mm, sitting just behind the wrist camera lens.
        # Same rotation as the camera; the camera looks along EE +z, so "behind" is 0.0135 m back along EE z.
        cam_x, _, cam_z = self.cfg.wrist_cam_pos
        d435_cfg = sim_utils.CuboidCfg(
            size=(0.090, 0.025, 0.025),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.15, 0.15), roughness=0.5),
        )
        d435_cfg.func(
            "/World/envs/env_.*/Robot/pagbot/kinova_arm_end_effector_link/D435_visual",
            d435_cfg,
            translation=(cam_x, 0.0, cam_z - 0.0135),   # housing centred on the finger plane; only the colour lens is off-centre
            orientation=(0.0, 0.7071, -0.7071, 0.0),
        )

        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(visible=False))

        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])
        # Finger drive type (the USD says "acceleration", see finger_drive_type in the cfg)
        for prim in self.sim.stage.Traverse():
            if prim.GetName() in ("kinova_arm_left_finger_bottom_joint", "kinova_arm_right_finger_bottom_joint"):
                prim.GetAttribute("drive:angular:physics:type").Set(self.cfg.finger_drive_type)
        self.scene.articulations["robot"] = self.robot
        self.scene.articulations["corn_plant"] = self.corn_plant
        self.scene.sensors["wrist_camera"] = self.wrist_camera
        self.scene.sensors["scene_camera"] = self.scene_camera

        # Visual dirt ground
        dirt_cfg = sim_utils.MeshCuboidCfg(
            size=(50.0, 50.0, 0.001),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.25, 0.12), roughness=1.0),
        )
        dirt_cfg.func("/World/DirtGround", dirt_cfg, translation=(0.0, 0.0, -0.001))

        # Sun light (no dome light: visible_in_primary_ray crashed syntheticdata in v1)
        sun_cfg = sim_utils.DistantLightCfg(intensity=3000.0, color=(1.0, 0.95, 0.8), angle=0.5)
        sun_cfg.func("/World/Sun", sun_cfg)

        # Light-blue sky: a big sphere around everything (cameras see its inside).
        # Emissive so it looks the same everywhere; no shadows so the sun still lights the scene.
        sky_cfg = sim_utils.SphereCfg(
            radius=50.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.75, 0.95), emissive_color=(0.55, 0.75, 0.95), roughness=1.0
            ),
        )
        sky_prim = sky_cfg.func("/World/Sky", sky_cfg)
        for prim in Usd.PrimRange(sky_prim):
            if prim.GetTypeName() == "Sphere":
                prim.GetAttribute("doubleSided").Set(True)   # render the inside faces too
                prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

    def _leaf_frames(self):
        """Per bending leaf, in the plant frame at rest: a point on the blade's midline halfway along the middle
        segment, the leaf's length direction, and the blade's surface normal.
        (The segment's centre of mass is not usable: for an arched blade it lies in the air under the arch.)"""
        stage = self.sim.stage
        plant = stage.GetPrimAtPath("/World/envs/env_0/CornPlant")
        to_plant = np.array(UsdGeom.Xformable(plant).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
        mids, lens, nrms = [], [], []
        for name in self.LEAF_NAMES:
            pts = []
            for prim in Usd.PrimRange(stage.GetPrimAtPath(f"/World/envs/env_0/CornPlant/{name}_s1")):
                if prim.GetTypeName() == "Mesh" and not prim.GetName().startswith("col"):   # skip collider slabs
                    p = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                    m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ to_plant
                    pts.append(p @ m[:3, :3] + m[3, :3])          # row vectors
            pts = np.concatenate(pts)
            # Length direction = largest spread of the segment's vertices
            _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
            length = vt[0]
            # Midline point: average of the vertices closest to the middle of the segment along its length
            # (they sit on both edges of the blade, so their average is on the midline)
            proj = (pts - pts.mean(axis=0)) @ length
            near = pts[np.argsort(np.abs(proj - np.median(proj)))[:4]]
            mid = near.mean(axis=0)
            # Normal = smallest spread of the vertices around that point (local, so the arch does not tilt it)
            local = pts[np.argsort(np.linalg.norm(pts - mid, axis=1))[:8]]
            _, _, vt_local = np.linalg.svd(local - local.mean(axis=0))
            normal = vt_local[2]
            mids.append(mid)
            lens.append(length)
            nrms.append(normal)
        to_t = lambda a: torch.tensor(np.array(a), dtype=torch.float32, device=self.device)
        return to_t(mids), to_t(lens), to_t(nrms)

    def _leaf_points_in_bodies(self, mids, n_points):
        """Per bending leaf and segment (s0, s1, s2): n_points sampled uniformly over the segment's mesh surface,
        expressed in that segment body's frame. Also the mid-blade points (mids, plant frame) in the s1 body frame.
        Read from the USD of env 0 at rest. A physics body's frame is its prim transform without scale."""
        stage = self.sim.stage
        plant_path = "/World/envs/env_0/CornPlant"
        to_plant = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(plant_path)).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()).GetInverse())
        rng = np.random.default_rng(0)
        all_pts, mid_s1 = [], []
        for i, name in enumerate(self.LEAF_NAMES):
            leaf_pts = []
            for k in range(3):
                body = stage.GetPrimAtPath(f"{plant_path}/{name}_s{k}")
                # Body frame in the plant frame (row-vector convention: p_plant = q @ rot + trans)
                m = np.array(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ to_plant
                rot = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=1, keepdims=True)   # drop any scale
                trans = m[3, :3]
                # Triangles of the segment's meshes, in the plant frame
                tris = []
                for prim in Usd.PrimRange(body):
                    if prim.GetTypeName() != "Mesh" or prim.GetName().startswith("col"):   # visual blade only
                        continue
                    mesh = UsdGeom.Mesh(prim)
                    mm = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ to_plant
                    p = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64) @ mm[:3, :3] + mm[3, :3]
                    idx = mesh.GetFaceVertexIndicesAttr().Get()
                    start = 0
                    for count in mesh.GetFaceVertexCountsAttr().Get():
                        for j in range(1, count - 1):      # fan triangulation
                            tris.append(p[[idx[start], idx[start + j], idx[start + j + 1]]])
                        start += count
                tris = np.array(tris)                                                # (T, 3, 3)
                # Area-weighted random triangles, uniform random point in each
                area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
                pick = rng.choice(len(tris), size=n_points, p=area / area.sum())
                u, v = rng.random(n_points), rng.random(n_points)
                flip = u + v > 1.0
                u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
                t = tris[pick]
                pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
                leaf_pts.append((pts - trans) @ rot.T)                               # into the body frame
                if k == 1:
                    mid_s1.append((mids[i].cpu().numpy() - trans) @ rot.T)
            all_pts.append(leaf_pts)
        to_t = lambda a: torch.tensor(np.array(a), dtype=torch.float32, device=self.device)
        return to_t(all_pts), to_t(mid_s1)

    def _arm_base_pose_w(self):
        # World pose of the arm base frame: base_link pose plus the fixed mount offset
        body_pos_w = self.robot.data.body_pos_w[:, self._base_body_id]
        body_quat_w = self.robot.data.body_quat_w[:, self._base_body_id]
        return combine_frame_transforms(body_pos_w, body_quat_w, self._base_offset)

    # ------------------------------------------------------------------
    # Actions: [x, y, z, qw, qx, qy, qz, gripper] in the arm base frame
    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Split and clean the action
        pos_b = actions[:, 0:3]
        quat_b = normalize(actions[:, 3:7])
        gripper = actions[:, 7:8].clamp(0.0, 1.0)
        if self.cfg.gripper_speed is None:
            self._gripper_cmd = gripper[:, 0]
        else:                                                    # walk towards the command at the real gripper's speed
            v = self.cfg.gripper_speed
            self._gripper_cmd = self._gripper_cmd + (gripper[:, 0] - self._gripper_cmd).clamp(-v, v)

        # Arm base frame -> world frame (IK below works in world frame)
        base_pos_w, base_quat_w = self._arm_base_pose_w()
        pos_w, quat_w = combine_frame_transforms(base_pos_w, base_quat_w, pos_b, quat_b)
        self._ik.set_command(torch.cat([pos_w, quat_w], dim=-1))


    def _apply_action(self) -> None:
        # Runs every physics step (4x per action): one IK step towards the commanded pose
        jacobian = self.robot.root_physx_view.get_jacobians()[:, self._ee_jacobi_idx, :, self._arm_joint_ids]
        ee_pos_w = self.robot.data.body_pos_w[:, self._ee_body_id]
        ee_quat_w = self.robot.data.body_quat_w[:, self._ee_body_id]
        arm_pos = self.robot.data.joint_pos[:, self._arm_joint_ids]

        # Physics blow-up guard: a non-finite Jacobian or arm state would crash the IK solve. Report what went bad,
        # hold the arm for those envs, and end their episode (time-out) so they reset.
        finite = (torch.isfinite(jacobian).flatten(1).all(dim=1) & torch.isfinite(ee_pos_w).all(dim=1)
                  & torch.isfinite(ee_quat_w).all(dim=1) & torch.isfinite(arm_pos).all(dim=1))
        if not finite.all():
            new = ~finite & ~self._physics_broken
            if new.any():
                e = int(torch.nonzero(new)[0, 0])
                plant_q = self.corn_plant.data.joint_pos[e]
                plant_x = self.corn_plant.data.body_pos_w[e]
                bad_leaf_q = [self.corn_plant.joint_names[i] for i in torch.nonzero(~torch.isfinite(plant_q))[:, 0].tolist()]
                bad_leaf_b = [self.corn_plant.body_names[i] for i in torch.nonzero(~torch.isfinite(plant_x).all(dim=1))[:, 0].tolist()]
                print(f"[V2] physics blow-up in env {e} at episode step {int(self.episode_length_buf[e])}: "
                      f"arm joints finite {bool(torch.isfinite(arm_pos[e]).all())}, "
                      f"non-finite leaf joints {bad_leaf_q[:6]}{' ...' if len(bad_leaf_q) > 6 else ''}, "
                      f"non-finite plant bodies {bad_leaf_b[:6]}{' ...' if len(bad_leaf_b) > 6 else ''}")
            self._physics_broken |= ~finite
            jacobian = torch.nan_to_num(jacobian, nan=0.0, posinf=0.0, neginf=0.0)
            ee_pos_w = torch.nan_to_num(ee_pos_w, nan=0.0, posinf=0.0, neginf=0.0)
            ee_quat_w = torch.where(finite.unsqueeze(1), ee_quat_w, torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device))
            arm_pos = torch.nan_to_num(arm_pos, nan=0.0, posinf=0.0, neginf=0.0)
        arm_targets = self._ik.compute(ee_pos_w, ee_quat_w, jacobian, arm_pos)
        # Broken envs: hold the default arm pose until their reset
        default_arm = self.robot.data.default_joint_pos[:, self._arm_joint_ids]
        arm_targets = torch.where(self._physics_broken.unsqueeze(1), default_arm, arm_targets)

        # Keep targets inside the joint limits
        limits = self.robot.data.soft_joint_pos_limits[:, self._arm_joint_ids]
        arm_targets = torch.clamp(arm_targets, limits[..., 0], limits[..., 1])

        # Gripper: both fingers get the same target (0 open .. 1 closed). Virtual linkage, like the real gripper's
        # single motor: while closing, the target stays within finger_sync_lead of the less-closed finger, so a
        # finger stopped by the leaf holds the other back instead of letting it close on air.
        finger_q = self.robot.data.joint_pos[:, self._finger_joint_ids]
        closure = (finger_q - self._gripper_open) / (self._gripper_closed - self._gripper_open)   # (N, 2)
        slowest = closure.min(dim=1).values
        target = torch.where(
            self._gripper_cmd > slowest,
            torch.minimum(self._gripper_cmd, slowest + self.cfg.finger_sync_lead),
            self._gripper_cmd,
        ).unsqueeze(1)
        self._finger_targets = self._gripper_open + target * (self._gripper_closed - self._gripper_open)

        self.robot.set_joint_position_target(arm_targets, joint_ids=self._arm_joint_ids)
        self.robot.set_joint_position_target(self._finger_targets, joint_ids=self._finger_joint_ids)
        self._joint_pos_targets = torch.cat([arm_targets, self._finger_targets], dim=-1)

    # ------------------------------------------------------------------
    # Observations: observation.state = [arm joints (6), gripper (1), EE xyz (3), EE quat wxyz (4)]
    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        arm_pos = self.robot.data.joint_pos[:, self._arm_joint_ids]

        # Gripper 0 (open) .. 1 (closed), read from the right finger
        right_q = self.robot.data.joint_pos[:, self._finger_joint_ids[1]]
        gripper = (right_q - self._gripper_open[1]) / (self._gripper_closed[1] - self._gripper_open[1])

        # EE pose in the arm base frame, quaternion with w >= 0
        base_pos_w, base_quat_w = self._arm_base_pose_w()
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            base_pos_w, base_quat_w,
            self.robot.data.body_pos_w[:, self._ee_body_id],
            self.robot.data.body_quat_w[:, self._ee_body_id],
        )
        ee_quat_b = quat_unique(ee_quat_b)

        state = torch.cat([arm_pos, gripper.unsqueeze(-1), ee_pos_b, ee_quat_b], dim=-1)
        return {"policy": state}

    # ------------------------------------------------------------------
    # No RL in v2: zero reward. Success = the grasp below held for success_hold_steps in a row.
    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _touching(self, sensor):
        # (N, n_filters) bool: this finger link is pressing on each filtered plant body
        forces = sensor.data.force_matrix_w[:, 0]                  # (N, n_filters, 3)
        return torch.norm(forces, dim=-1) > self.cfg.contact_force_min

    def target_candidates(self, env_id: int) -> list:
        # Leaf indices that pass the rough reachability filter, best first for this env's instruction
        return list(self._leaf_order[env_id])

    def set_target_leaf(self, env_id: int, leaf: int):
        # Make `leaf` this env's target (e.g. the scripted expert found the preferred leaf cannot be grasped).
        # Also updates the rest mid-blade point used as the target position.
        self._leaf_idx[env_id] = leaf
        plant_pos = self.corn_plant.data.root_pos_w[env_id]
        plant_quat = self.corn_plant.data.root_quat_w[env_id]
        self._target_leaf_world[env_id] = plant_pos + quat_apply(plant_quat, self._leaf_mid_local[leaf])

    def target_leaf_point_w(self) -> torch.Tensor:
        # (N, 3) world position of each env's target leaf mid-blade point, moving with the bending leaf
        envs = torch.arange(self.num_envs, device=self.device)
        body = self._leaf_seg_ids[self._leaf_idx, 1]
        s1_pos = self.corn_plant.data.body_pos_w[envs, body]
        s1_quat = self.corn_plant.data.body_quat_w[envs, body]
        return s1_pos + quat_apply(s1_quat, self._leaf_mid_s1[self._leaf_idx])

    def target_leaf_points_w(self) -> torch.Tensor:
        # (N, 3 * P, 3) world positions of the surface points of each env's target leaf (all three segments)
        envs = torch.arange(self.num_envs, device=self.device)
        bodies = self._leaf_seg_ids[self._leaf_idx]                               # (N, 3)
        pos = self.corn_plant.data.body_pos_w[envs.unsqueeze(1), bodies]          # (N, 3, 3)
        quat = self.corn_plant.data.body_quat_w[envs.unsqueeze(1), bodies]        # (N, 3, 4)
        pts = self._leaf_seg_pts[self._leaf_idx]                                  # (N, 3, P, 3)
        n_pts = pts.shape[2]
        quat = quat.unsqueeze(2).expand(-1, -1, n_pts, -1)
        world = pos.unsqueeze(2) + quat_apply(quat.reshape(-1, 4), pts.reshape(-1, 3)).reshape(pts.shape)
        return world.reshape(self.num_envs, -1, 3)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Time-out, or the physics blew up (see _apply_action)
        time_out = (self.episode_length_buf >= self.max_episode_length - 1) | self._physics_broken

        # 1. Gripper commanded closed and near the closed position (0 open .. 1 closed)
        right_q = self.robot.data.joint_pos[:, self._finger_joint_ids[1]]
        closure = (right_q - self._gripper_open[1]) / (self._gripper_closed[1] - self._gripper_open[1])
        closing = self._gripper_cmd > 0.5
        near_closed = closure >= self.cfg.grasp_min_closure

        # 2. Target leaf enclosed: some of its surface points inside the box between the fingers (EE frame)
        ee_pos_w = self.robot.data.body_pos_w[:, self._ee_body_id]
        ee_quat_w = self.robot.data.body_quat_w[:, self._ee_body_id]
        pts_w = self.target_leaf_points_w()                                       # (N, M, 3)
        n_pts = pts_w.shape[1]
        pts_ee = quat_apply_inverse(
            ee_quat_w.unsqueeze(1).expand(-1, n_pts, -1).reshape(-1, 4), (pts_w - ee_pos_w.unsqueeze(1)).reshape(-1, 3)
        ).reshape(self.num_envs, n_pts, 3)
        inside = ((pts_ee - self._finger_box_center).abs() <= self._finger_box_half).all(dim=-1)   # (N, M)
        n_inside = inside.sum(dim=1)
        enclosed = n_inside >= self.cfg.enclosed_min_points

        # Success: all of the above, held for success_hold_steps in a row
        grasp = closing & near_closed & enclosed
        self._hold_steps = torch.where(grasp, self._hold_steps + 1, torch.zeros_like(self._hold_steps))
        success = self._hold_steps >= self.cfg.success_hold_steps

        # Info only: mid-blade point in the EE frame, finger and stalk contacts
        leaf_ee = quat_apply_inverse(ee_quat_w, self.target_leaf_point_w() - ee_pos_w)
        in_box = ((leaf_ee - self._finger_box_center).abs() <= self._finger_box_half).all(dim=1)
        c = self.finger_contacts
        left = self._touching(c["left_finger_prox"]) | self._touching(c["left_finger_dist"])
        right = self._touching(c["right_finger_prox"]) | self._touching(c["right_finger_dist"])
        ee_stalk = torch.norm(self.ee_stalk_contact.data.force_matrix_w[:, 0, 0], dim=-1) > self.cfg.contact_force_min
        seg_idx = self._leaf_idx.unsqueeze(1) * 3 + torch.arange(3, device=self.device)   # filter = leaf * 3 + segment
        stalk = left[:, self._stalk_filter] | right[:, self._stalk_filter] | ee_stalk

        self.grasp_info = {
            "closing": closing, "closure": closure, "near_closed": near_closed,
            "n_inside": n_inside, "enclosed": enclosed,
            "hold_steps": self._hold_steps.clone(), "success": success,
            "leaf_ee": leaf_ee, "in_box": in_box, "stalk": stalk,
            "left_on_leaf": left.gather(1, seg_idx).any(dim=1), "right_on_leaf": right.gather(1, seg_idx).any(dim=1),
            "any_leaf_left": left[:, :self._stalk_filter].any(dim=1),
            "any_leaf_right": right[:, :self._stalk_filter].any(dim=1),
        }
        if not self.cfg.success_terminates:          # replay with held frames: keep the episode running
            return torch.zeros_like(success), time_out
        return success, time_out

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # Robot back to the default pose, joint targets too
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = torch.zeros_like(joint_pos)
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self.scene.env_origins[env_ids]
        root_state[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)
        self._finger_targets[env_ids] = self._finger_start
        self._ik.reset(env_ids)

        # Plant pose: random x/y around the nominal spot and random yaw about the stalk (domain randomization)
        n = len(env_ids)
        plant_pos = torch.zeros(n, 3, device=self.device)
        plant_pos[:, 0] = self.cfg.plant_nominal_xy[0] + sample_uniform(-self.cfg.plant_pos_range_x, self.cfg.plant_pos_range_x, (n,), self.device)
        plant_pos[:, 1] = self.cfg.plant_nominal_xy[1] + sample_uniform(-self.cfg.plant_pos_range_y, self.cfg.plant_pos_range_y, (n,), self.device)
        plant_pos += self.scene.env_origins[env_ids]
        yaw = sample_uniform(-self.cfg.plant_yaw_range, self.cfg.plant_yaw_range, (n,), self.device)
        zeros = torch.zeros(n, device=self.device)
        plant_quat = quat_from_euler_xyz(zeros, zeros, yaw)
        self.corn_plant.write_root_pose_to_sim(torch.cat([plant_pos, plant_quat], dim=-1), env_ids=env_ids)
        self.corn_plant.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids=env_ids)
        # Leaves back to their rest shape (all leaf joints at 0, at rest)
        leaf_pos = self.corn_plant.data.default_joint_pos[env_ids]
        self.corn_plant.write_joint_state_to_sim(leaf_pos, torch.zeros_like(leaf_pos), None, env_ids)
        self.corn_plant.set_joint_position_target(leaf_pos, env_ids=env_ids)

        # Instruction: lowest or highest reachable leaf, at random
        instr = torch.randint(0, len(self.INSTRUCTIONS), (n,), device=self.device)
        self._instr_idx[env_ids] = instr

        # Target: mid-blade points of all bending leaves in the world for this plant pose;
        # reachable = within target_reach_max of the arm base and at least target_min_height above the ground.
        # (A rough filter: the scripted expert checks each candidate by trying it and may move the target down
        # the list with set_target_leaf.)
        L = len(self.LEAF_NAMES)
        mids = plant_pos.unsqueeze(1) + quat_apply(
            plant_quat.unsqueeze(1).expand(n, L, 4).reshape(-1, 4), self._leaf_mid_local.repeat(n, 1)
        ).reshape(n, L, 3)
        base_pos, _ = self._arm_base_pose_w()
        dist = torch.norm(mids - base_pos[env_ids].unsqueeze(1), dim=-1)
        height = mids[..., 2] - self.scene.env_origins[env_ids, 2].unsqueeze(1)
        reachable = (dist <= self.cfg.target_reach_max) & (height >= self.cfg.target_min_height)
        # Rank by height: lowest first for instruction 0, highest first for 1; unreachable leaves last
        key = torch.where(instr.unsqueeze(1) == 0, height, -height)
        key = torch.where(reachable, key, torch.full_like(key, 1e9))
        order = key.argsort(dim=1)
        env_list = env_ids.tolist() if torch.is_tensor(env_ids) else list(env_ids)
        for i, e in enumerate(env_list):
            self.instructions[e] = self.INSTRUCTIONS[int(instr[i])]
            self._leaf_order[e] = [int(k) for k in order[i] if reachable[i, k]]
        # Best candidate; if none is reachable, fall back to the closest leaf (flagged in _target_reachable)
        closest = dist.argmin(dim=1)
        any_reachable = reachable.any(dim=1)
        leaf_idx = torch.where(any_reachable, order[:, 0], closest)
        self._leaf_idx[env_ids] = leaf_idx
        self._target_reachable[env_ids] = any_reachable
        self._target_leaf_world[env_ids] = mids[torch.arange(n, device=self.device), leaf_idx]
        self._hold_steps[env_ids] = 0
        self._physics_broken[env_ids] = False
        self._gripper_cmd[env_ids] = self.cfg.gripper_start
