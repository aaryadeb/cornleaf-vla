"""
List the collision setup of the gripper finger links in the robot USD: which prims under each finger link have
a collider, whether it is enabled, its approximation, and any filtered pairs / collision groups that could stop
a finger from touching the plant.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\finger_colliders.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Finger collider check.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom, UsdPhysics

ROBOT = "C:/Users/deb8/Documents/isaac_sim_io4ag/isaac_sim_assets/kinova_arm_isaaclab.usda"

stage = Usd.Stage.Open(ROBOT)
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "guide", "render"])
for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
    name = prim.GetName()
    if "finger" not in name or not name.endswith("_link"):
        continue
    print(f"\n== {prim.GetPath()}")
    if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
        print("   filtered pairs:", UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets())
    n = 0
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        n += 1
        enabled = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        approx = p.GetAttribute("physics:approximation").Get() if p.HasAttribute("physics:approximation") else None
        size = bbox.ComputeWorldBound(p).ComputeAlignedRange().GetSize()
        print(f"   collider {p.GetPath().name:30s} type {p.GetTypeName():8s} enabled {enabled} approx {approx} "
              f"purpose {UsdGeom.Imageable(p).GetPurposeAttr().Get()} bbox_cm ({size[0]*100:.1f}, {size[1]*100:.1f}, {size[2]*100:.1f})")
    if n == 0:
        print("   NO COLLIDER under this link")

# Collision groups that mention finger links
for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
    if prim.IsA(UsdPhysics.CollisionGroup):
        targets = UsdPhysics.CollisionGroup(prim).GetCollidersCollectionAPI().GetIncludesRel().GetTargets()
        if any("finger" in str(t) for t in targets):
            print(f"\ncollision group {prim.GetPath()}: {targets}")

simulation_app.close()
