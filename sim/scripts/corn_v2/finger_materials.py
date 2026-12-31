"""List the gripper's meshes and their materials / colours in the spawned sim (one Isaac start, no pictures)."""
import argparse
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app
from pxr import Gf, Usd, UsdGeom, UsdShade
stage = Usd.Stage.Open("C:/Users/deb8/Documents/isaac_sim_io4ag/isaac_sim_assets/kinova_arm_isaaclab.usda")
for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
    p = str(prim.GetPath())
    if ("finger" in p or "gripper" in p) and prim.IsA(UsdGeom.Gprim) and "collision" not in p:
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        colours = {}
        if mat:
            for q in Usd.PrimRange(mat.GetPrim(), Usd.TraverseInstanceProxies()):
                for a in q.GetAttributes():
                    if "olor" in a.GetName() and a.Get() is not None:
                        colours[a.GetName()] = a.Get()
        subsets = [(s.GetPrim().GetName(), str(UsdShade.MaterialBindingAPI(s).ComputeBoundMaterial()[0].GetPath())) for s in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim))]
        print("[MAT]", p, "| proxy", prim.IsInstanceProxy(), "|", mat.GetPath() if mat else None, colours, subsets, flush=True)
simulation_app.close()
