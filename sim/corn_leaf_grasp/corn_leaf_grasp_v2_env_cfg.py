"""
Configuration for the Corn Leaf Grasp v2 environment (demo recording + VLA eval, no RL).

Differences from v0:
- 30 Hz control (physics 120 Hz, decimation 4).
- Action = absolute EE pose in the arm base frame + gripper (8 values):
  [x, y, z, qw, qx, qy, qz, gripper], gripper 0 = open, 1 = closed.
  Isaac differential IK turns the pose into joint targets.
- Wrist camera (D435 colour) + scene camera (Spinel 94 deg, rear-left plate corner), both 512x384 RGB (4:3, 2026-12-07).
- Plant collision enabled. Episode limit 20 s.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


def wrist_cam_rot(tilt_deg):
    """Wrist camera offset rotation (opengl: looks along -z, image up = +y): along the gripper axis, then tilted toward
    the fingers (image top) by tilt_deg about the camera's own x axis. = quat (0, a, -a, 0) * (cos h, sin h, 0, 0)."""
    a, h = 0.7071, math.radians(tilt_deg) / 2
    return (-a * math.sin(h), a * math.cos(h), -a * math.cos(h), a * math.sin(h))


# 12 deg toward the fingers since 2026-12-11 (Aarya): the closed fingertips sit ~26.7 deg off the untilted axis, the
# D435 colour vertical half-FOV is 21.7 deg; 12 deg shows them at the top centre (wrist_tilt_test.py sheets).
# The real D435 needs a matching 12 deg wedge. Checkpoints trained before (rerender_512 data) used 0: evaluate them
# with scripted_expert.py --wrist_tilt_deg 0.
WRIST_CAM_TILT_DEG = 12.0

ASSET_DIR = "C:/Users/deb8/Documents/isaac_sim_io4ag/isaac_sim_assets"

# Real Gen3 Lite joint limits (Kinova URDF, ros_kortex gen3_lite_macro.xacro), deg, +/- per joint 1..6
REAL_ARM_LIMITS_DEG = (153.55, 149.54, 149.54, 148.97, 144.96, 148.97)
REAL_ARM_LIMITS_DEG_MARGIN5 = tuple(v - 5.0 for v in REAL_ARM_LIMITS_DEG)


@configclass
class CornLeafGraspV2EnvCfg(DirectRLEnvCfg):

    # ---------------------------------------------------------------
    # env: 120 Hz physics / decimation 4 = 30 Hz actions and camera frames
    # ---------------------------------------------------------------
    decimation = 4
    episode_length_s = 20.0
    action_space = 8         # xyz (3) + quat wxyz (4) + gripper (1)
    observation_space = 14   # arm joints (6) + gripper (1) + EE xyz (3) + EE quat wxyz (4)
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,   # render once per action step (30 Hz)
        # No DLSS (chosen when the cameras were 256x256, below its minimum input size; FXAA gave fewer black frames)
        render=sim_utils.RenderCfg(antialiasing_mode="FXAA"),
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=3.5,
        replicate_physics=True,
    )

    # ---------------------------------------------------------------
    # Robot: Kinova Gen3 Lite (6-DOF) on fixed Jackal base. Same as v0.
    # ---------------------------------------------------------------
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/kinova_arm_isaaclab.usda",
            activate_contact_sensors=True,
            # No gravity on the robot: the real Kinova compensates gravity itself (base is fixed anyway).
            # The USD's physics:gravityScale overrides are not read by PhysX.
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.05),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={
                "kinova_arm_joint_1": -0.3491,
                "kinova_arm_joint_2": -2.3562,
                "kinova_arm_joint_3": -2.6878,
                "kinova_arm_joint_4":  0.3491,
                "kinova_arm_joint_5": -1.3963,
                "kinova_arm_joint_6":  0.3491,
                # spawn with the gripper 75% open (gripper_start = 0.25): base = (1 - 0.25) * 0.95
                "kinova_arm_left_finger_bottom_joint":  -0.7125,
                "kinova_arm_right_finger_bottom_joint":  0.7125,
                # fingertips follow the base joints through PhysX mimic joints (tip = -0.676 * base);
                # start them consistent, or the mimic constraint snaps the gripper shut at reset
                "kinova_arm_left_finger_tip_joint":  0.4817,
                "kinova_arm_right_finger_tip_joint": -0.4817,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "kinova_arm": ImplicitActuatorCfg(
                joint_names_expr=["kinova_arm_joint_[1-6]"],
                stiffness=625.0,
                damping=50.0,
            ),
            # Both finger base joints are driven; the env keeps them in step (finger_sync_lead), like the real
            # gripper's single motor + linkage
            "kinova_fingers": ImplicitActuatorCfg(
                joint_names_expr=[
                    "kinova_arm_left_finger_bottom_joint",
                    "kinova_arm_right_finger_bottom_joint",
                ],
                # Real torques (finger_drive_type "force"), 2026-12-30: limit 1 N m = about 10 N at the fingertips.
                # Before, 625 / 50 with the USD's "acceleration" drive = scaled by the finger's 18 g: 0.5 N from a leaf
                # pushed a finger fully open and it could stay jammed there (scripts/corn_v2/jam_test.py).
                stiffness=5.0,
                damping=0.4,
                effort_limit_sim=1.0,
            ),
            # Fingertip joints have no actuator on purpose: the USD couples them to the base joints with PhysX mimic
            # joints (gearing 0.676, as in Kinova's URDF). That is why Isaac Lab warns "12 != 14" actuated joints.
            "jackal_wheels": ImplicitActuatorCfg(
                joint_names_expr=[
                    "front_left_wheel",
                    "front_right_wheel",
                    "rear_left_wheel",
                    "rear_right_wheel",
                ],
                stiffness=1000000.0,
                damping=100000.0,
            ),
        },
    )

    # Body names (checked 2026-12-02 against the printed body list).
    ee_body_name: str = "kinova_arm_end_effector_link"
    # The arm base is merged into the Jackal base_link (no separate body), so the arm base frame
    # is base_link shifted by this offset (no rotation). Joint 1 sits at (0.12, 0, 0.31225) in base_link;
    # the Gen3 Lite base frame (the one Kortex reports poses in) is 0.12825 m below joint 1.
    arm_base_body_name: str = "base_link"
    arm_base_offset: tuple = (0.12, 0.0, 0.184)

    # Drive type of the two finger base joints: "force" (stiffness in N m/rad) or the USD's "acceleration" (see the
    # kinova_fingers actuator above). old_gripper() below gives the gripper used before 2026-12-30.
    finger_drive_type: str = "force"
    # Closing / opening speed: how far the gripper may move per step (0 open .. 1 closed). Measured on the 137 real demos of
    # 2026-12-30: 0.015 per frame, 1.6 s from 75% open to shut. None = as fast as the drive goes (before 2026-12-31).
    gripper_speed: float | None = 0.015
    # Finger joint targets for gripper = 0 (open) and 1 (closed): (left, right).
    # Checked 2026-12-02: at joint angle 0 the fingertips meet (closed); limits are left [-0.96, 0.087], right [-0.087, 0.96].
    gripper_open: tuple = (-0.95, 0.95)       # just inside the 0.96 limit
    gripper_closed: tuple = (0.0, 0.0)
    # Gripper command held at spawn / reset (0 open .. 1 closed). 75% open (2026-12-04, Aarya): tip gap 7.6 cm vs 4.9 cm
    # half open, same expert success; fully open (10.2 cm) disturbed the leaves more and lost most Leaf_004 grasps.
    # Must match the finger joint_pos in the robot init_state above.
    gripper_start: float = 0.25
    # Arm joint limits (deg, +/- per joint 1..6) written into the sim at startup; None = the robot USD's limits.
    # The USD gives J2/J3 J1's +/-154.1 deg (real: 149.54); see REAL_ARM_LIMITS_DEG above.
    arm_joint_limits_deg: tuple | None = None
    # Virtual linkage between the fingers (the real gripper has one motor driving both): while closing, neither
    # finger's target may run more than this far (0..1 of the full stroke) ahead of the less-closed finger. A finger
    # blocked by the leaf then holds the other back, and pushes the leaf to the centre until both pinch it.
    # (A PhysX mimic joint between the two base joints was tried 2026-12-03: it broke the left fingertip mimic.)
    finger_sync_lead: float = 0.15

    # Differential IK: absolute pose command, damped least squares
    ik: DifferentialIKControllerCfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
    )

    # ---------------------------------------------------------------
    # Corn plant: corn_plant_articulated.usda, built from corn_plant_dense.usda by
    # scripts/corn_v2/build_articulated_plant.py. Stalk fixed to the world; each leaf below 1.2 m is a 3-segment
    # blade chain (joints Leaf_XXX_j0 at the collar, j1, j2) with rotational springs, so the arm can push it aside.
    # ---------------------------------------------------------------
    corn_plant: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/CornPlant",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/corn_plant_articulated.usda",
            activate_contact_sensors=True,      # for the leaf-contact success check
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,           # the modelled droop is the rest shape; springs add the give
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=False,  # leaf sheaths overlap around the stalk
                solver_position_iteration_count=16,   # light leaf links touching a stiff arm need more iterations
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.3, 0.381, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={".*": 0.0},
        ),
        # Leaf springs: stiff near the stalk, floppy at the tip (N m/rad, N m s/rad). Segments are 20 g; damping is
        # ~critical for the inertia outboard of each joint; small armature keeps the light links stable in contact.
        actuators={
            "leaf_collar": ImplicitActuatorCfg(joint_names_expr=[".*_j0.*"], stiffness=0.3, damping=0.07, armature=2e-4),
            "leaf_mid": ImplicitActuatorCfg(joint_names_expr=[".*_j1.*"], stiffness=0.1, damping=0.02, armature=2e-4),
            "leaf_outer": ImplicitActuatorCfg(joint_names_expr=[".*_j2.*"], stiffness=0.05, damping=0.01, armature=2e-4),
        },
    )

    # ---------------------------------------------------------------
    # Cameras, 512x384 RGB (4:3), updated every action step
    # ---------------------------------------------------------------
    # Wrist: spawned on the EE rigid body. Rotation quat (0, 0.7071, -0.7071, 0) in USD camera axes ("opengl":
    # looks along -Z, +Y up) = looks along the gripper axis (EE +z), D435 long axis along the finger closing
    # direction (EE y), as on the real robot.
    # Position measured on the real robot (2026-12-02): lens plate 65 mm to the side (EE x) of the plane through
    # both fingers, 50 mm behind the palm face and 130 mm behind the closed fingertips.
    # From the USD meshes (EE frame): palm face z = 0.078 -> 0.028; closed fingertip z = 0.157 -> 0.027. Use 0.028.
    # Corrected 2026-12-21 from real frames (robot/tools/fit_wrist_cam.py: Kinova's gripper meshes fitted to an open and
    # a closed gripper frame, 12 deg wedge). The D435 housing is centred on the finger plane, but its COLOUR lens sits
    # ~32 mm to one side (EE -y = image right), so the real fingertips close LEFT of the image centre. Fits: y -29.5
    # (open) / -32.3 (closed) mm, x 53-58 mm, z 31-34 mm. Until then this was (0.065, 0.0, 0.028) (tips in the middle).
    wrist_cam_pos: tuple = (0.055, -0.031, 0.031)
    wrist_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/pagbot/kinova_arm_end_effector_link/wrist_cam_v2",
        update_period=0.0,
        height=384,
        width=512,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            # D435 colour stream at 640x480 (4:3), resized to 512x384. fx 603.5 px at 640 wide, read from the real
            # camera 2026-12-08 (fy 603.05) -> 55.9 x 43.4 deg FOV. The rerender_512 data (2026-12-07) used fx 615
            # (55.0 deg). Until 2026-12-07 this was aperture 3.6 mm = 86 deg, the D435 depth imager's FOV.
            # Principal point not modelled (real ppx 309.9 / ppy 249.0, about 10 px off centre).
            focal_length=1.93,
            horizontal_aperture=1.93 * 640 / 603.5,
            vertical_aperture=1.93 * 480 / 603.5,
            clipping_range=(0.05, 100.0),   # far enough to see the sky sphere (r = 50 m)
        ),
        offset=TiledCameraCfg.OffsetCfg(pos=wrist_cam_pos, rot=wrist_cam_rot(WRIST_CAM_TILT_DEG), convention="opengl"),
    )

    # Scene: Spinel 5MP WDR USB camera, 3.6 mm lens, 94 deg horizontal FOV, run at 640x480 and resized to 512x384.
    # Real mount (Aarya, measured 2026-12-17): Jackal top plate, 15 cm left and 18 cm behind the Jackal centre, lens
    # 31 cm above the ground, yaw 30 deg from forward toward the plant, pitch 16 deg up (measured 12; 16 matched the
    # real demo frames best, spinel_fit). Env frame = Jackal centre x/y, z above the ground.
    # Until 2026-12-17: camera_mount_study.py candidate #7, eye (-0.20, 0.20, 0.264), target (0.3, 0.381, 0.65)
    # (yaw ~20 deg, pitch ~36 deg); all sim data before the Spinel re-render used that.
    scene_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/SceneCamera",
        update_period=0.0,
        height=384,
        width=512,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=3.6,
            horizontal_aperture=7.721,      # 2 * 3.6 * tan(47 deg) -> 94 deg
            vertical_aperture=5.791,        # 4:3
            clipping_range=(0.05, 100.0),   # far enough to see the sky sphere (r = 50 m)
        ),
    )
    scene_camera_eye: tuple = (-0.18, 0.15, 0.31)
    # Aim refitted 2026-12-21 to the permanent mount (robot/reference_frames/real_spinel_start39_2026-12-21_newmount.png,
    # arm at #39, gripper 75% open): yaw 19.5, pitch 19.25, roll 0, eye unchanged; fitted on the arm + gripper only
    # (scripts/corn_v2/camera_fit_scene.py, IoU 0.82). Pinhole fit to a barrel-distorted lens: refit after calibrating.
    # 2026-12-17 to 12-21 (run 9 / run 10 data): target (0.6525, 0.6306, 0.5856) = yaw 30, pitch 16.
    scene_camera_target: tuple = (0.7099, 0.4651, 0.6397)   # eye + unit vector at yaw 19.5, pitch 19.25

    # Target leaf: the lowest (or highest, per instruction) leaf whose mid-blade point is within reach (metres). Leaf_002's mid-blade sits ~0.39 m
    # high and grasping it makes the arm hit the Jackal, so the minimum height excludes it.
    target_reach_max: float = 0.70        # from the arm base; rough filter (the scripted expert tries each candidate)
    target_min_height: float = 0.42       # above the ground

    # Success (geometric, no contact sensing; successes are reviewed by hand), all held for success_hold_steps:
    #   - gripper commanded closed and near the closed position (closure >= grasp_min_closure)
    #   - target leaf enclosed: at least enclosed_min_points of its surface points (leaf_points_per_segment sampled
    #     on each of its 3 segments, moving with the bending leaf) inside the box between the fingers, EE frame:
    #     x across the finger width, y closing direction, z along the fingers (finger base ~0.09 to tips ~0.165)
    # Only logged (grasp_info): stalk / finger contacts and the mid-blade point's position in the EE frame.
    contact_force_min: float = 0.01       # N; contact sensors (info only)
    grasp_min_closure: float = 0.7        # gripper state (0 open .. 1 closed); first guess, tune from logged closures
    finger_box_center: tuple = (0.0, 0.0, 0.1275)   # EE frame, m
    finger_box_half: tuple = (0.015, 0.015, 0.0375)
    leaf_points_per_segment: int = 200
    enclosed_min_points: int = 3
    success_hold_steps: int = 30          # 1 s at 30 Hz
    # False: success is still computed (grasp_info["success"]) but does not end the episode, so a replay can keep
    # recording held frames after it (rerender_demos.py --post_hold). Default True for recording and eval.
    success_terminates: bool = True

    # Plant placement, randomized at every reset (env-local metres, radians)
    # Robot faces +x, so its centerline is the x axis. Stalk nominally 15 in (0.381 m) out to the side, so the
    # leaves do not start pressed against the arm.
    plant_nominal_xy: tuple = (0.3, 0.381)
    plant_pos_range_x: float = 0.10       # +/- along the robot (forward/back)
    plant_pos_range_y: float = 0.05       # +/- sideways: stalk stays 13-17 in from the centerline
    plant_yaw_range: float = 3.14159      # +/- about the stalk: full turn, so any leaf can face the robot


def old_gripper(cfg):
    """The weak finger drive used before 2026-12-30 (all evals up to run 11), to repeat old results."""
    fingers = cfg.robot.actuators["kinova_fingers"]
    fingers.stiffness, fingers.damping, fingers.effort_limit_sim = 625.0, 50.0, None
    cfg.finger_drive_type = "acceleration"
    cfg.gripper_speed = None
