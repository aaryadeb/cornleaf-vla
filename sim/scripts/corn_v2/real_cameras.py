"""
The real robot's two cameras in the sim (2026-12-29) and the look randomization, used by rerender_demos.py and
scripted_expert.py with --real_lens. Without that flag nothing here runs and the env cfg cameras are as before.

    import real_cameras as rc              # after the AppLauncher
    rc.setup(env_cfg)                      # before gym.make: wide renders for lens_warp.py
    ...
    look = rc.Look(raw_env)                # after gym.make: aims the scene camera (fitted pose)
    look.apply(look.draw(rng))             # new random look (once per episode); look.apply(look.NEUTRAL) = none
    wrist, scene = rc.frames(raw_env)      # two 512x384x3 pictures through the real lenses
"""
import colorsys
import math
import re
import sys

try:
    import cv2                                                                # needed by lens_warp
except ImportError:
    sys.path.append("C:/isaacsim/exts/omni.pip.compute/pip_prebundle")
    import cv2
import carb
import numpy as np
import torch
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

import lens_warp

# Fitted 2026-12-29 to real_spinel_start39_2026-12-29_secured.png through the measured lens (camera_fit_pose.py):
# position AND angle. Pitch / roll agree with the door edges in the photo; the 12-21 photo gives the same position
# within 1 cm. z is 5 cm lower than the tape measure (0.31 from the floor): what counts is the height relative to the arm.
SCENE_EYE = (-0.170, 0.156, 0.261)
SCENE_AIM = (12.3, 27.0, 3.1)            # yaw toward the plant, pitch up, roll (deg)

GROUNDS = {"brown": (0.35, 0.25, 0.12), "grey": (0.30, 0.30, 0.30), "beige": (0.50, 0.42, 0.30)}
LEAF_RGB = None                          # mean colour of the leaf texture, read once


def quat(axis, deg):
    h = math.radians(deg) / 2
    v = [0.0, 0.0, 0.0]
    v["xyz".index(axis)] = math.sin(h)
    return Gf.Quatd(math.cos(h), Gf.Vec3d(*v))


def aim_quat(yaw, pitch, roll):
    """World-convention camera rotation (forward +x, up +z), as camera_fit_render.py."""
    return quat("z", yaw) * quat("y", -pitch) * quat("x", roll)


def kelvin_rgb(t):
    """Colour of a lamp at t kelvin (2000-6600 K), scaled so the strongest channel is 1 (common fit to black-body data)."""
    g = (99.47 * math.log(t / 100) - 161.12) / 255
    b = (138.52 * math.log(t / 100 - 10) - 305.04) / 255
    return (1.0, min(1.0, g), min(1.0, b))


def setup(cfg):
    """Wide centred pinholes, big enough for every ray of the real pictures."""
    for cam, lens in ((cfg.scene_camera, lens_warp.SCENE), (cfg.wrist_camera, lens_warp.WRIST)):
        cam.width, cam.height = lens["wide_w"], lens["wide_h"]
        cam.spawn.horizontal_aperture = cam.spawn.focal_length * lens["wide_w"] / lens["wide_f"]
        cam.spawn.vertical_aperture = cam.spawn.focal_length * lens["wide_h"] / lens["wide_f"]
    # The finger colours have to be changed while the env builds its scene
    from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env import CornLeafGraspV2Env
    build = CornLeafGraspV2Env._setup_scene

    def build_and_colour(env):
        build(env)
        colour_fingers(env.sim.stage)

    CornLeafGraspV2Env._setup_scene = build_and_colour


def colour_fingers(stage):
    """The robot file has bright blue fingertips. The real fingers are white with an almost black pad on the inner side and a
    black tip: each finger mesh is replaced by two, a white shell and a dark pad. Must run while the scene is being built."""
    robot = "/World/envs/env_0/Robot/pagbot/"
    dark, white = [stage.GetPrimAtPath(robot + "Looks/" + m) for m in ("material_0E86", "material_CDD2D1")]
    for prim in Usd.PrimRange(dark):
        if prim.GetAttribute("inputs:diffuse_color_constant"):
            prim.GetAttribute("inputs:diffuse_color_constant").Set(Gf.Vec3f(0.02, 0.02, 0.025))
    for part in ("prox", "dist"):
        fingers = {}
        for side in ("left", "right"):
            name = "%s_finger_%s_link" % (side, part)
            stage.GetPrimAtPath(robot + "kinova_arm_%s/visuals" % name).SetInstanceable(False)
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(robot + "kinova_arm_%s/visuals/%s/mesh" % (name, name)))
            fingers[side] = mesh
        cache = UsdGeom.XformCache()
        to_ee = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(robot + "kinova_arm_end_effector_link")).GetInverse()
        tris = {}
        for side, mesh in fingers.items():
            m = np.array(cache.GetLocalToWorldTransform(mesh.GetPrim()) * to_ee)
            pts = np.array(mesh.GetPointsAttr().Get()) @ m[:3, :3] + m[3, :3]              # EE frame: z along the fingers
            assert set(mesh.GetFaceVertexCountsAttr().Get()) == {3}
            tris[side] = pts[np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
        for side, other in (("left", "right"), ("right", "left")):
            mesh, tri = fingers[side], tris[side]
            inward = tris[other].mean(axis=(0, 1)) - tri.mean(axis=(0, 1))
            inward[2] = 0.0
            inward /= np.linalg.norm(inward)
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            z = tri[:, :, 2].mean(axis=1)
            is_dark = n @ inward > 0.3
            if part == "dist":
                is_dark |= z > z.max() - 0.4 * (z.max() - z.min())                        # the tip
            faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            points = np.array(mesh.GetPointsAttr().Get())
            for label, pick, mat in (("pad", is_dark, dark), ("shell", ~is_dark, white)):
                used, index = np.unique(faces[pick], return_inverse=True)
                # directly under the link: a colour bound on "visuals" would win over the one bound here
                link = stage.GetPrimAtPath(robot + "kinova_arm_%s_finger_%s_link" % (side, part))
                piece = UsdGeom.Mesh.Define(stage, link.GetPath().AppendChild("finger_" + label))
                piece.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points[used].astype(np.float32)))
                piece.CreateFaceVertexIndicesAttr(Vt.IntArray(index.reshape(-1).tolist()))
                piece.CreateFaceVertexCountsAttr(Vt.IntArray([3] * int(pick.sum())))
                piece.CreateSubdivisionSchemeAttr("none")
                piece.CreateDoubleSidedAttr(True)
                piece.AddTransformOp().Set(cache.GetLocalToWorldTransform(mesh.GetPrim()) * cache.GetLocalToWorldTransform(link).GetInverse())
                UsdShade.MaterialBindingAPI.Apply(piece.GetPrim()).Bind(UsdShade.Material(mat), UsdShade.Tokens.strongerThanDescendants)
                bound = UsdShade.MaterialBindingAPI(piece.GetPrim()).ComputeBoundMaterial()[0].GetPrim()
                assert bound == mat, (label, bound)
            mesh.GetPrim().SetActive(False)
            print("[LOOK] %s %s finger: %d of %d faces dark" % (side, part, is_dark.sum(), len(z)), flush=True)


def frames(raw):
    wide = [c.data.output["rgb"][0, :, :, :3].cpu().numpy() for c in (raw.wrist_camera, raw.scene_camera)]
    return lens_warp.warp(lens_warp.WRIST, wide[0]), lens_warp.warp(lens_warp.SCENE, wide[1])


class Look:
    NEUTRAL = None

    def __init__(self, raw):
        self.raw = raw
        stage = self.stage = raw.sim.stage
        self.sun = stage.GetPrimAtPath("/World/Sun")
        self.sky, self.ground = self.shader("/World/Sky"), self.shader("/World/DirtGround")
        self.settings = carb.settings.get_settings()
        self.wrist = stage.GetPrimAtPath("/World/envs/env_0/Robot/pagbot/kinova_arm_end_effector_link/wrist_cam_v2")
        off = raw.cfg.wrist_camera.offset
        self.wrist_pos, self.wrist_rot = Gf.Vec3d(*off.pos), Gf.Quatd(off.rot[0], Gf.Vec3d(*off.rot[1:]))
        self.make_leaf_materials()
        self.make_arm_material()
        self.apply(self.NEUTRAL)

    def shader(self, path):
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(path)):
            if prim.GetTypeName() == "Shader":
                return UsdShade.Shader(prim)
        raise RuntimeError("no shader under " + path)

    def make_leaf_materials(self):
        """Each leaf (and the stalk parts together) gets its own copy of its material, so it can have its own tint."""
        global LEAF_RGB
        plant = "/World/envs/env_0/CornPlant"
        self.leaf_tex = {}                                                    # leaf name -> its colour texture shaders
        copies = {}
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(plant)):
            if prim.GetTypeName() != "Mesh" or prim.GetName().startswith("col"):
                continue
            hit = re.search(r"Leaf_\d+", str(prim.GetPath()))
            leaf = hit.group(0) if hit else "stalk"
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPath()
            key = (leaf, mat.name)
            if key not in copies:
                path = Sdf.Path("%s/LeafLooks/%s_%s" % (plant, leaf, mat.name))
                self.stage.DefinePrim(path, "Material").GetReferences().AddInternalReference(mat)
                copies[key] = UsdShade.Material(self.stage.GetPrimAtPath(path))
                tex = UsdShade.Shader(self.stage.GetPrimAtPath(path.AppendChild("Image_Texture")))
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1, 1, 1, 1))
                self.leaf_tex.setdefault(leaf, []).append(tex)
                if LEAF_RGB is None and mat.name == "Maize":
                    img = cv2.imread(tex.GetInput("file").Get().resolvedPath)
                    LEAF_RGB = np.median(img[..., ::-1].reshape(-1, 3), axis=0) / 255.0
            UsdShade.MaterialBindingAPI(prim).Bind(copies[key], UsdShade.Tokens.strongerThanDescendants)
        self.leaves = sorted(self.leaf_tex)
        print("[LOOK] %d leaf groups, %d materials, texture colour %s" % (len(self.leaves), len(copies), np.round(LEAF_RGB, 2)), flush=True)

    def make_arm_material(self):
        """One plain grey for the arm links and the arm base (not the gripper), so its brightness can change: the real
        arm is dark against the bright wall in the Spinel picture, the sim's white one can vanish against a white sky."""
        self.arm = UsdShade.Shader.Define(self.stage, "/World/LookArm/Shader")
        self.arm.CreateIdAttr("UsdPreviewSurface")
        self.arm.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        self.arm.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        mat = UsdShade.Material.Define(self.stage, "/World/LookArm")
        mat.CreateSurfaceOutput().ConnectToSource(self.arm.ConnectableAPI(), "surface")
        robot = "/World/envs/env_0/Robot/pagbot/"
        paths = [robot + "kinova_arm_%s_link/visuals" % n for n in ("shoulder", "arm", "forearm", "lower_wrist", "upper_wrist")]
        self.stage.GetPrimAtPath(robot + "base_link/visuals").SetInstanceable(False)      # or its parts cannot be recoloured
        for path in paths + [robot + "base_link/visuals/base_link"]:
            prim = self.stage.GetPrimAtPath(path)
            if not prim or prim.IsInstanceProxy():
                print("[LOOK] cannot recolour", path, flush=True)
                continue
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)

    def draw(self, rng):
        """One episode's look; everything is plain numbers, saved with the episode."""
        u = lambda a, b: float(rng.uniform(a, b))
        if rng.random() < 0.5:                                                # white / light grey room, a little warm or cool
            v, w = u(0.75, 0.95), u(-0.05, 0.05)
            sky = [v * (1 + w), v, v * (1 - w)]
        else:                                                                 # any colour, not too saturated or dark
            sky = list(colorsys.hsv_to_rgb(u(0, 1), u(0.1, 0.6), u(0.35, 1.0)))
        kind = str(rng.choice(sorted(GROUNDS)))
        b = u(0.6, 1.4)
        h, s, v = u(-6, 6), u(0.75, 1.15), u(0.65, 1.2)                       # whole plant; each leaf adds a little
        leaves = {n: [h + u(-2, 2), s + u(-0.05, 0.05), v + u(-0.05, 0.1)] for n in self.leaves}
        return {"scene_pos_m": [u(-0.01, 0.01) for _ in range(3)], "scene_rot_deg": [u(-2, 2) for _ in range(3)],
                "wrist_pos_m": [u(-0.003, 0.003) for _ in range(3)], "wrist_rot_deg": [u(-1, 1) for _ in range(3)],
                "ambient": u(0.7, 2.2), "sun_gain": u(0.4, 1.6), "sun_elevation_deg": u(25, 90), "sun_azimuth_deg": u(-180, 180), "sun_kelvin": u(2700, 6500),
                "sky_rgb": sky, "ground": kind, "ground_rgb": [c * b for c in GROUNDS[kind]], "arm_grey": u(0.05, 0.8), "leaf_hsv": leaves}

    def apply(self, look):
        """look = a draw(), or None: the fitted cameras and the env's own light and colours."""
        n = look or {"scene_pos_m": [0] * 3, "scene_rot_deg": [0] * 3, "wrist_pos_m": [0] * 3, "wrist_rot_deg": [0] * 3}
        dev = self.raw.device
        # Scene camera: fixed in the world
        eye = self.raw.scene.env_origins[:1] + torch.tensor(SCENE_EYE, device=dev) + torch.tensor(n["scene_pos_m"], device=dev, dtype=torch.float32)
        q = aim_quat(*[a + d for a, d in zip(SCENE_AIM, n["scene_rot_deg"])])
        self.raw.scene_camera.set_world_poses(eye, torch.tensor([[q.GetReal(), *q.GetImaginary()]], device=dev, dtype=torch.float32), convention="world")
        # Wrist camera: rides on the gripper, so only its offset changes
        r = n["wrist_rot_deg"]
        q = self.wrist_rot * quat("x", r[0]) * quat("y", r[1]) * quat("z", r[2])
        self.wrist.GetAttribute("xformOp:translate").Set(self.wrist_pos + Gf.Vec3d(*n["wrist_pos_m"]))
        op = self.wrist.GetAttribute("xformOp:orient")
        op.Set(q if "quatd" in str(op.GetTypeName()) else Gf.Quatf(q))
        if look is None:
            look = {"arm_grey": 0.8, "ambient": 1.0, "sun_gain": 1.0, "sun_elevation_deg": 90.0, "sun_azimuth_deg": 0.0, "sun_rgb": (1.0, 0.95, 0.8),
                    "sky_rgb": (0.55, 0.75, 0.95), "ground_rgb": GROUNDS["brown"], "leaf_hsv": {k: (0, 1, 1) for k in self.leaves}}
        # Sun: shines along its own -z; straight down at elevation 90
        self.sun.GetAttribute("inputs:intensity").Set(3000.0 * look["sun_gain"])
        self.sun.GetAttribute("inputs:color").Set(Gf.Vec3f(*(look.get("sun_rgb") or kelvin_rgb(look["sun_kelvin"]))))
        q = quat("z", look["sun_azimuth_deg"]) * quat("y", 90.0 - look["sun_elevation_deg"])
        op = self.sun.GetAttribute("xformOp:orient")
        op.Set(q if "quatd" in str(op.GetTypeName()) else Gf.Quatf(q))
        # Light from all around (room light). The sky and everything in the shade get their brightness from it; a surface
        # colour above 1 or a brighter emission changes nothing in this render mode (tried).
        self.settings.set("/rtx/sceneDb/ambientLightIntensity", float(look["ambient"]))
        for name in ("diffuseColor", "emissiveColor"):
            self.sky.GetInput(name).Set(Gf.Vec3f(*look["sky_rgb"]))
        self.arm.GetInput("diffuseColor").Set(Gf.Vec3f(*[float(look["arm_grey"])] * 3))
        self.ground.GetInput("diffuseColor").Set(Gf.Vec3f(*look["ground_rgb"]))
        # Leaves: the texture is multiplied by the gain that moves its average colour by the drawn hue / sat / value
        lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        h0, s0, v0 = colorsys.rgb_to_hsv(*LEAF_RGB)
        for leaf, (dh, s, v) in look["leaf_hsv"].items():
            new = np.array(colorsys.hsv_to_rgb((h0 + dh / 360.0) % 1.0, min(1.0, s0 * s), min(1.0, v0 * v)))
            gain = lin(np.maximum(new, 0.01)) / lin(LEAF_RGB)
            for tex in self.leaf_tex[leaf]:
                tex.GetInput("scale").Set(Gf.Vec4f(*[float(g) for g in gain], 1.0))
