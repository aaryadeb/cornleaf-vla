"""
Check real_cameras.py: fitted views at #39 (gripper at 75 % and closed), each random part on its own, sky levels.

    isaaclab.bat -p scripts/corn_v2/real_cameras_check.py --headless
"""
import argparse
import sys
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--out", default="C:/IsaacLab/outputs/corn_v2/camera_fit_2026-12-29/check.npz")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import numpy as np
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg
sys.path.insert(0, "C:/IsaacLab/scripts/corn_v2")
import real_cameras as rc

cfg = CornLeafGraspV2EnvCfg()
cfg.scene.num_envs = 1
cfg.episode_length_s = 3600.0
cfg.plant_pos_range_x = cfg.plant_pos_range_y = cfg.plant_yaw_range = 0.0
for i, v in enumerate((-51.88, -108.57, -110.3, 56.36, -88.51, 3.15)):
    cfg.robot.init_state.joint_pos["kinova_arm_joint_%d" % (i + 1)] = float(np.radians(v))
cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
rc.setup(cfg)
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=cfg)
raw = env.unwrapped
look = rc.Look(raw)
obs, _ = env.reset()
hold = torch.cat([obs["policy"][0, 7:14], torch.tensor([cfg.gripper_start], device=raw.device)]).unsqueeze(0)
out = {}


def shot(name, action=hold, steps=12):
    for _ in range(steps):
        env.step(action)
    w, s = rc.frames(raw)
    out[name + "_wrist"], out[name + "_scene"] = w, s
    print("[CHECK] %-14s wrist mean %.0f, scene mean %.0f, sky pixel %s" % (name, w.mean(), s.mean(), s[200, 5]), flush=True)


shot("neutral", steps=30)
close = hold.clone(); close[0, 7] = 1.0
shot("closed", close, 45)
shot("open_again", hold, 45)
base = look.draw(np.random.default_rng(0))
zero = {k: [0.0] * 3 for k in ("scene_pos_m", "scene_rot_deg", "wrist_pos_m", "wrist_rot_deg")}
same = {**zero, "arm_grey": 0.8, "ambient": 1.0, "sun_gain": 1.0, "sun_elevation_deg": 90.0, "sun_azimuth_deg": 0.0, "sun_rgb": (1.0, 0.95, 0.8),
        "sky_rgb": (0.55, 0.75, 0.95), "ground_rgb": rc.GROUNDS["brown"], "leaf_hsv": {k: (0, 1, 1) for k in look.leaves}}
for name, change in (("wristjit", {"wrist_rot_deg": [0.0, 5.0, 0.0]}), ("scenejit", {"scene_rot_deg": [5.0, 0.0, 0.0]}),
                     ("hue_minus", {"leaf_hsv": {k: (-8, 1, 1) for k in look.leaves}}), ("hue_plus", {"leaf_hsv": {k: (8, 1, 1) for k in look.leaves}}),
                     ("leaf_one", {"leaf_hsv": {k: ((0, 1, 1) if k != "Leaf_004" else (0, 1, 0.4)) for k in look.leaves}}),
                     ("sunlow", {"sun_elevation_deg": 25.0, "sun_azimuth_deg": 90.0}), ("arm_dark", {"arm_grey": 0.05, "sky_rgb": (0.9,) * 3, "ambient": 1.5}), ("sun16", {"sun_gain": 1.6}),
                     *[("amb%.1f" % n, {"sky_rgb": (0.9,) * 3, "ambient": n}) for n in (0.5, 1.0, 1.5, 2.0, 3.0)]):
    look.apply({**same, **change})
    shot(name)
for i in range(12):
    look.apply(look.draw(np.random.default_rng(i)))
    shot("rand%d" % i)
np.savez_compressed(args_cli.out, **out)
print("[CHECK] wrote", args_cli.out, flush=True)
env.close()
simulation_app.close()
