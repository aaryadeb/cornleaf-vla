"""
Corn leaf grasp environment for Kinova arm on pagbot.
"""

import gymnasium as gym

from . import agents
from .corn_leaf_grasp_env import CornLeafGraspEnv
from .corn_leaf_grasp_env_cfg import CornLeafGraspEnvCfg

##
# Register Gym environments.
##

gym.register(
    id="Isaac-CornLeafGrasp-v0",
    entry_point="isaaclab_tasks.direct.corn_leaf_grasp:CornLeafGraspEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": CornLeafGraspEnvCfg,
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:CornLeafGraspPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        "skrl_sac_cfg_entry_point": f"{agents.__name__}:skrl_sac_cfg.yaml",
    },
)

# v2: absolute EE-pose actions at 30 Hz, wrist + scene cameras. For demo recording and VLA eval (no RL agents).
gym.register(
    id="Isaac-CornLeafGrasp-v2",
    entry_point="isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env:CornLeafGraspV2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg:CornLeafGraspV2EnvCfg",
    },
)
