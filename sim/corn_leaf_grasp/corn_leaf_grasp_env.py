"""Corn Leaf Grasp Environment."""
from __future__ import annotations

#from isaaclab.sensors.camera import TiledCamera, TiledCameraCfg

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.utils.math import sample_uniform
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
import omni.kit.commands


from .corn_leaf_grasp_env_cfg import CornLeafGraspEnvCfg



class CornLeafGraspEnv(DirectRLEnv):
    cfg: CornLeafGraspEnvCfg

    # Leaf_002 and Leaf_004 only — Leaf_003 dropped
    LEAF_OFFSETS = torch.tensor([
        [-0.073,  0.006 - 0.11, 0.380],   # Leaf_002
        [ 0.079,  0.000 - 0.11, 0.528],   # Leaf_004
    ])  # (2, 3)

    def __init__(self, cfg: CornLeafGraspEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Joint indices
        self._arm_joint_ids, _ = self.robot.find_joints([
            "kinova_arm_joint_1", "kinova_arm_joint_2", "kinova_arm_joint_3",
            "kinova_arm_joint_4", "kinova_arm_joint_5", "kinova_arm_joint_6",
        ])
        self._finger_joint_ids, _ = self.robot.find_joints([
            "kinova_arm_left_finger_bottom_joint",
            "kinova_arm_right_finger_bottom_joint",
        ])
        self._all_joint_ids = self._arm_joint_ids + self._finger_joint_ids

        # End effector body index
        ee_body_ids, _ = self.robot.find_bodies(self.cfg.ee_body_name)
        self._ee_body_id = ee_body_ids[0]

        # Joint position targets buffer — initialized to partially extended pose
        init_joint_pos = torch.tensor([
            -0.3491,     # kinova_arm_joint_1
            -2.3562,   # kinova_arm_joint_2  -60deg
            -2.6878,     # kinova_arm_joint_3
             0.3491,   # kinova_arm_joint_4  -90deg
            -1.3963,     # kinova_arm_joint_5
             0.3491,     # kinova_arm_joint_6
            -0.9599,  # left_finger
            -0.0880,  # right_finger
        ], device=self.device)
        self._joint_pos_targets = init_joint_pos.unsqueeze(0).expand(
            self.num_envs, -1
        ).clone()

        # Per-env target leaf — world position stored directly to avoid buffering issues
        self._target_leaf_world = torch.zeros(self.num_envs, 3, device=self.device)

        # Cached grasp alignment from _get_rewards — read in _get_dones
        self._grasp_alignment = torch.zeros(self.num_envs, device=self.device)

        # Success/timeout counters for batch logging
        self._success_count = 0
        self._timeout_count = 0

        # Initial leaf position buffer
        self._initial_leaf_pos = torch.zeros(self.num_envs, 3, device=self.device)

        # Joint limits in radians
        self._joint_limits = torch.tensor([
            [-2.356,  2.356],   # joint 1  (±135°)
            [-2.356,  2.690],   # joint 2  (asymmetric — prevents swinging through base)
            [-2.690,  2.690],   # joint 3
            [-2.590,  2.590],   # joint 4
            [-2.570,  2.570],   # joint 5
            [-2.590,  2.590],   # joint 6
            [-0.960,  0.087],   # left finger
            [-0.087,  0.960],   # right finger
        ], device=self.device)

        self._leaf_offsets = self.LEAF_OFFSETS.to(self.device)

    # ------------------------------------------------------------------
    # Scene
    # ------------------------------------------------------------------
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.corn_plant = RigidObject(self.cfg.corn_plant)

        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(
                visible=False,   # hide the grid plane visually
            ),
        )
        
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])
        #self.wrist_camera = TiledCamera(self.cfg.wrist_camera)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["corn_plant"] = self.corn_plant
        #self.scene.sensors["wrist_camera"] = self.wrist_camera

        # Visual dirt ground on top
        dirt_cfg = sim_utils.MeshCuboidCfg(
            size=(50.0, 50.0, 0.001),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.25, 0.12),
                roughness=1.0,
                metallic=0.0,
            ),
        )
        dirt_cfg.func("/World/DirtGround", dirt_cfg, translation=(0.0, 0.0, -0.001))

        """ light_cfg = sim_utils.DomeLightCfg(
            intensity=1000.0,
            color=(1.0, 1.0, 1.0),
            visible_in_primary_ray=True,
        )
        light_cfg.func("/World/Light", light_cfg) """
        
        # Sun directional light
        sun_cfg = sim_utils.DistantLightCfg(
            intensity=3000.0,   # reduce from 5000
            color=(1.0, 0.95, 0.8),
            angle=0.5,
        )
        sun_cfg.func("/World/Sun", sun_cfg)

        

    # ------------------------------------------------------------------
    # Physics step
    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._joint_pos_targets += actions * self.cfg.action_scale
        self._joint_pos_targets = torch.clamp(
            self._joint_pos_targets,
            self._joint_limits[:, 0],
            self._joint_limits[:, 1],
        )

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(
            self._joint_pos_targets,
            joint_ids=self._all_joint_ids,
        )

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        joint_pos = self.robot.data.joint_pos[:, self._all_joint_ids]
        joint_vel = self.robot.data.joint_vel[:, self._all_joint_ids]
        ee_pos_w  = self.robot.data.body_pos_w[:, self._ee_body_id, :]
        ee_quat_w = self.robot.data.body_quat_w[:, self._ee_body_id, :]

        # Vector from EE to target leaf
        ee_to_leaf = self._target_leaf_world - ee_pos_w   # (N, 3)

        obs = torch.cat([
            joint_pos,   # 8
            joint_vel,   # 8
            ee_pos_w,    # 3
            ee_quat_w,   # 4
            ee_to_leaf,  # 3
        ], dim=-1)       # total: 26

        return {"policy": obs}

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        ee_pos  = self.robot.data.body_pos_w[:, self._ee_body_id, :]
        ee_quat = self.robot.data.body_quat_w[:, self._ee_body_id, :]  # (N,4) w,x,y,z

        # Distance to assigned target leaf
        dist = torch.norm(ee_pos - self._target_leaf_world, dim=-1)  # (N,)

        # ── Reach reward ─────────────────────────────────────────────────────
        reach_reward = self.cfg.reach_reward_scale * torch.exp(-8.0 * dist)

        # ── Proximity bonus ───────────────────────────────────────────────────
        proximity_bonus = torch.where(
            dist < 0.03,
            self.cfg.proximity_reward_scale * (0.03 - dist),
            torch.zeros_like(dist),
        )

        # ── Orientation reward ────────────────────────────────────────────────
        # Extract EE z-axis (approach/palm axis) from quaternion (w,x,y,z)
        w = ee_quat[:, 0]; x = ee_quat[:, 1]
        y = ee_quat[:, 2]; z = ee_quat[:, 3]

        ee_z = torch.stack([
            2.0*(x*z + w*y),
            2.0*(y*z - w*x),
            1.0 - 2.0*(x*x + y*y),
        ], dim=-1)  # (N, 3)

        # Grasp alignment: EE z-axis (palm normal) should point in +X world direction.
        # This simultaneously ensures:
        #   (1) Finger plane lies in the world YZ plane
        #   (2) Arm approaches from the robot side (+X), not the back (-X)
        grasp_alignment = ee_z[:, 1].clamp(-1.0, 1.0)  # was [:, 0]

        # Cache for use in _get_dones (avoids recomputing)
        self._grasp_alignment = grasp_alignment.detach()

        # Gate by proximity — orientation contributes from ~40cm out
        proximity_weight   = torch.exp(-2.0 * dist)
        orientation_reward = self.cfg.orientation_reward_scale * grasp_alignment * proximity_weight

        if self.common_step_counter % 1000 == 0:
            print(f"[ORI] grasp={grasp_alignment.mean().item():.3f} ori_rew={orientation_reward.mean().item():.3f}")

        return reach_reward + proximity_bonus + orientation_reward

    # ------------------------------------------------------------------
    # Termination
    # ------------------------------------------------------------------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        ee_pos = self.robot.data.body_pos_w[:, self._ee_body_id, :]
        dist   = torch.norm(ee_pos - self._target_leaf_world, dim=-1)

        # Success: within 10cm AND approaching from correct side (grasp_alignment > 0.5 ≈ within 60°)
        success = (dist < 0.03) & (self._grasp_alignment > 0.85)

        self._success_count += success.sum().item()
        self._timeout_count += time_out.sum().item()

        if self.common_step_counter % 1000 == 0 and self.common_step_counter > 0:
            total = self._success_count + self._timeout_count + 1e-6
            print(f"[DONE] step={self.common_step_counter} success={self._success_count} timeout={self._timeout_count} success_rate={self._success_count/total:.2%} dist_min={dist.min().item():.3f}m")
            self._success_count = 0
            self._timeout_count = 0

        return success, time_out

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # Reset robot state
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = torch.zeros_like(joint_pos)

        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        default_root_state[:, 7:] = 0.0

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # Reset joint targets to init pose
        init_pos = torch.tensor([
            -0.3491,     # kinova_arm_joint_1
            -2.3562,   # kinova_arm_joint_2  -60deg
            -2.6878,     # kinova_arm_joint_3
             0.3491,   # kinova_arm_joint_4  -90deg
            -1.3963,     # kinova_arm_joint_5
             0.3491,     # kinova_arm_joint_6
            -0.9599,  # left_finger
            -0.0880,  # right_finger
        ], device=self.device).unsqueeze(0).expand(len(env_ids), -1).clone()
        self._joint_pos_targets[env_ids] = init_pos

        # Fixed plant position — no randomization (kinematic objects don't move reliably)
        plant_pos = torch.zeros(len(env_ids), 3, device=self.device)
        plant_pos[:, 0] = 0.3 + sample_uniform(-0.05, 0.05, (len(env_ids),), self.device)
        plant_pos[:, 1] = 0.35 + sample_uniform(-0.05, 0.05, (len(env_ids),), self.device)
        plant_pos[:, 2] = 0.0
        plant_pos += self.scene.env_origins[env_ids]

        plant_quat = torch.zeros(len(env_ids), 4, device=self.device)
        plant_quat[:, 0] = 1.0

        self.corn_plant.write_root_pose_to_sim(
            torch.cat([plant_pos, plant_quat], dim=-1), env_ids=env_ids
        )
        self.corn_plant.write_root_velocity_to_sim(
            torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids
        )

        # Randomly assign one of the 2 target leaves per environment
        leaf_idx = torch.randint(
            0, len(self._leaf_offsets), (len(env_ids),), device=self.device
        )

        # Store world position directly — avoids buffering lag from write_root_pose_to_sim
        self._target_leaf_world[env_ids] = plant_pos + self._leaf_offsets[leaf_idx]
        self._initial_leaf_pos[env_ids]  = plant_pos
