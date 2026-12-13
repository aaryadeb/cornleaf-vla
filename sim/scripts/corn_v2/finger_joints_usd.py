"""
Print the gripper finger joints of the robot USD: type, bodies, axis, limits, drive, and any PhysX mimic joint
attributes (used to couple the fingers like the real Gen3 Lite gripper).

Usage:
    .\isaaclab.bat -p scripts\corn_v2\finger_joints_usd.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Finger joint dump.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Usd

ROBOT = "C:/Users/deb8/Documents/isaac_sim_io4ag/isaac_sim_assets/kinova_arm_isaaclab.usda"

stage = Usd.Stage.Open(ROBOT)
for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
    if "finger" not in prim.GetName() or "joint" not in prim.GetName():
        continue
    print(f"\n== {prim.GetPath()}  type {prim.GetTypeName()}")
    print("   applied schemas:", list(prim.GetAppliedSchemas()))
    for attr in prim.GetAttributes():
        n = attr.GetName()
        if any(k in n for k in ("mimic", "drive", "limit", "axis", "lowerLimit", "upperLimit", "Gearing", "gearing")):
            print(f"   {n} = {attr.Get()}")
    for rel in prim.GetRelationships():
        print(f"   rel {rel.GetName()} -> {rel.GetTargets()}")

simulation_app.close()
