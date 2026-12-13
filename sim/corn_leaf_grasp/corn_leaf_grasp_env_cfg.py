"""
Configuration for the Corn Leaf Grasp environment.
Uses the Kinova arm (Jackal base fixed).
Physics leaf proxy: green cuboid box.
Visual corn plant: spawned separately in env file.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
#from isaaclab.sensors.camera import TiledCameraCfg   


@configclass
class CornLeafGraspEnvCfg(DirectRLEnvCfg):

    # ---------------------------------------------------------------
    # env
    # ---------------------------------------------------------------
    decimation = 2
    episode_length_s = 25.0      # reduced from 30.0 to keep value loss stable
    action_space = 8
    observation_space = 26       # no leaf tangent in obs (simplified orientation)
    state_space = 0
    action_scale = 0.05

    # ---------------------------------------------------------------
    # Simulation
    # ---------------------------------------------------------------
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=2,
    )

    # ---------------------------------------------------------------
    # Scene
    # ---------------------------------------------------------------
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4,
        env_spacing=3.5,
        replicate_physics=True,
    )

    # ---------------------------------------------------------------
    # Robot — Kinova arm on fixed Jackal base
    # ---------------------------------------------------------------
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path="C:/Users/deb8/Documents/isaac_sim_io4ag/isaac_sim_assets/kinova_arm_isaaclab.usda",
            activate_contact_sensors=True,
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
                "kinova_arm_left_finger_bottom_joint":  -0.9599,
                "kinova_arm_right_finger_bottom_joint": -0.0880,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "kinova_arm": ImplicitActuatorCfg(
                joint_names_expr=[
                    "kinova_arm_joint_1",
                    "kinova_arm_joint_2",
                    "kinova_arm_joint_3",
                    "kinova_arm_joint_4",
                    "kinova_arm_joint_5",
                    "kinova_arm_joint_6",
                ],
                stiffness=625.0,
                damping=50.0,
            ),
            "kinova_fingers": ImplicitActuatorCfg(
                joint_names_expr=[
                    "kinova_arm_left_finger_bottom_joint",
                    "kinova_arm_right_finger_bottom_joint",
                ],
                stiffness=625.0,
                damping=50.0,
            ),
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

    # ---------------------------------------------------------------
    # Corn plant
    # ---------------------------------------------------------------
    corn_plant: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/CornPlant",
        spawn=sim_utils.UsdFileCfg(
            usd_path="C:/Users/deb8/Documents/isaac_sim_io4ag/isaac_sim_assets/corn_plant_isaaclab.usda",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=False,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.3, 0.35, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # ---------------------------------------------------------------
    # Wrist camera (D435 RGB-D)
    # ---------------------------------------------------------------
    """ wrist_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/pagbot/kinova_arm_end_effector_link/wrist_camera",
        update_period=0.0333,
        height=224,    # smaller resolution for faster rendering
        width=224,
        data_types=["rgb", "depth"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=1.93,
            focus_distance=0.5,
            horizontal_aperture=3.6,
            vertical_aperture=2.7,
            clipping_range=(0.1, 10.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.062, 0.0, 0.02),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="ros",
        ),
    )  """

    # ---------------------------------------------------------------
    # Reward weights
    # ---------------------------------------------------------------
    reach_reward_scale: float = 4.0
    proximity_reward_scale: float = 5.0
    orientation_reward_scale: float = 5.0   # EE palm axis → +X world (finger plane → YZ)
    action_penalty: float = 0.0
    ee_body_name: str = "kinova_arm_end_effector_link"
