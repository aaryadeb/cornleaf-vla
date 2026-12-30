"""
Dump what the camera fit and the randomization need, arm at a start pose (no rendering of interest):
- robot_mesh.npz: every visible robot mesh as triangles in the env frame (tri: T x 3 x 3, link: T, names)
- plant materials and their shader inputs, printed.

    isaaclab.bat -p scripts/corn_v2/dump_scene.py --headless --start_joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15
"""
import argparse
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--start_joints_deg", type=float, nargs=6, required=True)
parser.add_argument("--out", default="C:/IsaacLab/outputs/corn_v2/camera_fit_2026-12-29/robot_mesh.npz")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdShade

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import matrix_from_quat
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg

cfg = CornLeafGraspV2EnvCfg()
cfg.scene.num_envs = 1
cfg.episode_length_s = 3600.0
cfg.plant_pos_range_x = cfg.plant_pos_range_y = cfg.plant_yaw_range = 0.0
for i, v in enumerate(args_cli.start_joints_deg):
    cfg.robot.init_state.joint_pos["kinova_arm_joint_%d" % (i + 1)] = float(np.radians(v))
cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=cfg)
raw = env.unwrapped
obs, _ = env.reset()
hold = torch.cat([obs["policy"][0, 7:14], torch.tensor([cfg.gripper_start], device=raw.device)]).unsqueeze(0)
for _ in range(12):
    obs, _, _, _, _ = env.step(hold)
print("[DUMP] joints", np.round(np.degrees(obs["policy"][0, :6].cpu().numpy()), 2), "gripper", float(obs["policy"][0, 6]), flush=True)

stage = raw.sim.stage
pos = raw.robot.data.body_pos_w[0].cpu().numpy() - raw.scene.env_origins[0].cpu().numpy()
rot = matrix_from_quat(raw.robot.data.body_quat_w[0]).cpu().numpy()
bodies = {n: i for i, n in enumerate(raw.robot.body_names)}
T, L, names = [], [], []
world = lambda prim: np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()):
    if prim.GetTypeName() != "Mesh":
        continue
    im = UsdGeom.Imageable(prim)
    if im.ComputeVisibility() == "invisible" or im.ComputePurpose() in ("guide", "proxy"):
        continue
    body = prim
    while body and body.GetName() not in bodies:
        body = body.GetParent()
    if not body:
        print("[DUMP] no body for", prim.GetPath())
        continue
    b = world(body)
    b[:3, :3] /= np.linalg.norm(b[:3, :3], axis=1, keepdims=True)          # physics body frame: no scale
    m = world(prim) @ np.linalg.inv(b)                                     # mesh -> body (row vectors)
    mesh = UsdGeom.Mesh(prim)
    p = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64) @ m[:3, :3] + m[3, :3]
    p = p @ rot[bodies[body.GetName()]].T + pos[bodies[body.GetName()]]
    idx, counts = np.array(mesh.GetFaceVertexIndicesAttr().Get()), np.array(mesh.GetFaceVertexCountsAttr().Get())
    s = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for j in range(1, counts.max() - 1):
        ok = counts > j + 1
        f = p[np.stack([idx[s[ok]], idx[s[ok] + j], idx[s[ok] + j + 1]], -1)]
        T.append(f); L.append(np.full(len(f), len(names)))
    names.append(str(prim.GetPath()))
    print("[DUMP]", prim.GetPath(), len(p), "points", np.round(p.min(0), 3), np.round(p.max(0), 3))
np.savez_compressed(args_cli.out, tri=np.concatenate(T).astype(np.float32), link=np.concatenate(L), names=np.array(names),
                    body_names=np.array(raw.robot.body_names), body_pos=pos, body_rot=rot)
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World"), Usd.TraverseInstanceProxies()):
    if prim.GetTypeName() == "Shader" and "/Robot/" not in str(prim.GetPath()):
        sh = UsdShade.Shader(prim)
        print("[MAT]", prim.GetPath(), sh.GetIdAttr().Get(), prim.GetAttribute("info:mdl:sourceAsset").Get() if prim.HasAttribute("info:mdl:sourceAsset") else "")
        for i in sh.GetInputs():
            print("      ", i.GetBaseName(), i.GetTypeName(), i.Get(), "<-", [str(c.GetPath()) for c in i.GetConnectedSources()[0][0].source.GetPrim().GetParent().GetChildren()][:0] if i.HasConnectedSource() else "")
bound = {}
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/CornPlant"), Usd.TraverseInstanceProxies()):
    if prim.GetTypeName() == "Mesh" and not prim.GetName().startswith("col"):
        m = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        bound.setdefault(str(m.GetPath()) if m else None, []).append(str(prim.GetPath()).split("CornPlant/")[1])
for k, v in bound.items():
    print("[BOUND]", k, len(v), v)
env.close()
simulation_app.close()
