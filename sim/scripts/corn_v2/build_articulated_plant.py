"""
Build an articulated corn plant from corn_plant_dense.usda: low leaves bend when the arm pushes them.

Each leaf in the model is a sheath mesh (wrapped around the stalk) and a blade mesh (one low-poly strip).
Output (corn_plant_articulated.usda), all bodies flat under /CornPlant with frames at the plant root:
    stalk           roots, silks, ears, tassels, top, all sheaths, and every leaf above RIGID_ABOVE (out of reach).
                    Articulation root; the env fixes it to the world.
    Leaf_XXX_s0..2  a reachable leaf's blade cut into N_SEG segments by distance from the stalk.
    joints          Leaf_XXX_j0 (stalk -> s0, at the collar), Leaf_XXX_j1 (s0 -> s1), Leaf_XXX_j2 (s1 -> s2),
                    3-axis rotational springs (D6, translation locked), limited to +/-LIMIT_DEG per axis.
Spring gains are set by the env (actuator cfg). Meshes keep their exact shape (transform baked in).
Colliders: each blade face gets its own 3 mm convex slab (colN_F prims, purpose guide = not rendered; one convex hull
per segment was up to 11 cm thick, so the gripper could not close on the leaf); ears and sheaths use convex hulls;
high rigid leaves do not collide.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\build_articulated_plant.py --headless
"""

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ASSET_DIR = "C:/Users/deb8/Documents/isaac_sim_io4ag/isaac_sim_assets"
SRC = f"{ASSET_DIR}/corn_plant_dense.usda"
OUT = f"{ASSET_DIR}/corn_plant_articulated.usda"
N_SEG = 3                 # blade segments per reachable leaf
RIGID_ABOVE = 1.2         # m; leaves whose lowest point is above this stay rigid (out of the arm's reach)
SHEATH_RADIUS = 0.05      # m; a mesh that stays this close to the stalk axis is a sheath
SEG_MASS = 0.02           # kg per blade segment (5 g went unstable in contact with the arm)
STALK_MASS = 0.5          # kg
COL_HALF_THICK = 0.0015   # m; blade colliders are 3 mm thick slabs, one per face (see write_face_colliders)
LIMIT_DEG = 70.0         # rotation limit per axis (40 was hit in most arm pushes, making the leaf rigid)
# Leaves left out of the plant entirely (sheath and blade). Leaf_002 (0.19-0.41 m) is never a target, and the arm's
# lower links squeezed it against the Jackal until the physics blew up (2026-12-03).
DROP_LEAVES = ["Leaf_002"]

time = Usd.TimeCode.Default()
src = Usd.Stage.Open(SRC)
plant_elements = src.GetPrimAtPath("/CornPlant/visual/Corn_plant/Plant_elements")

out = Usd.Stage.CreateInMemory()           # exported to OUT at the end (overwrites the previous build)
out.SetMetadata("metersPerUnit", 1.0)
out.SetMetadata("upAxis", "Z")
root = UsdGeom.Xform.Define(out, "/CornPlant").GetPrim()
out.SetDefaultPrim(root)
out.DefinePrim("/CornPlant/_materials").GetReferences().AddReference(
    "./maize_corn_plant_gitf/corn_plant_clean_v2.usda", "/root/_materials"
)


def world_points(mesh):
    """Mesh points in the plant frame (metres) and the mesh's baked transform."""
    pts = np.array(UsdGeom.Mesh(mesh).GetPointsAttr().Get(time), dtype=np.float64)
    matrix = UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(time)
    m = np.array(matrix, dtype=np.float64)            # row vectors: p_world = p @ m[:3,:3] + m[3,:3]
    return pts @ m[:3, :3] + m[3, :3], matrix


def write_mesh(src_mesh, dst_path, collide, faces=None):
    """Copy src_mesh (or only the faces listed in `faces`) to dst_path, with its transform baked in."""
    mesh = UsdGeom.Mesh(src_mesh)
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get(time))
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(time))
    points = np.array(mesh.GetPointsAttr().Get(time))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    if faces is None:
        faces = np.arange(len(counts))
    # face-vertex slots kept, and the points they use (compacted)
    slots = np.concatenate([np.arange(starts[f], starts[f] + counts[f]) for f in faces])
    used = np.unique(indices[slots])
    remap = {old: new for new, old in enumerate(used)}

    dst = UsdGeom.Mesh.Define(out, dst_path)
    dst.CreatePointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points[used]]))
    dst.CreateFaceVertexCountsAttr().Set(Vt.IntArray([int(c) for c in counts[faces]]))
    dst.CreateFaceVertexIndicesAttr().Set(Vt.IntArray([remap[i] for i in indices[slots]]))
    for name in ("orientation", "subdivisionScheme", "doubleSided"):
        attr = src_mesh.GetAttribute(name)
        if attr and attr.HasValue():
            dst.GetPrim().CreateAttribute(name, attr.GetTypeName()).Set(attr.Get(time))

    # Primvars (uv etc.) and normals, flattened and sliced to the kept elements
    def sliced(values, interp):
        values = np.array(values)
        if interp in ("vertex", "varying"):
            return values[used]
        if interp == "faceVarying":
            return values[slots]
        if interp == "uniform":
            return values[faces]
        return values
    for pv in UsdGeom.PrimvarsAPI(src_mesh).GetPrimvarsWithValues():
        interp = pv.GetInterpolation()
        vals = pv.ComputeFlattened(time)
        if vals is None:
            continue
        new = UsdGeom.PrimvarsAPI(dst.GetPrim()).CreatePrimvar(pv.GetPrimvarName(), pv.GetTypeName(), interp)
        new.Set(type(vals)(sliced(vals, interp).tolist()) if len(vals) else vals)
    normals = mesh.GetNormalsAttr()
    if normals and normals.HasValue():
        interp = mesh.GetNormalsInterpolation()
        n = sliced(normals.Get(time), interp)
        dst.CreateNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in n]))
        dst.SetNormalsInterpolation(interp)

    _, matrix = world_points(src_mesh)
    UsdGeom.Xformable(dst).AddTransformOp().Set(matrix)
    mat, _ = UsdShade.MaterialBindingAPI(src_mesh).ComputeBoundMaterial()
    if mat:
        UsdShade.MaterialBindingAPI.Apply(dst.GetPrim())
        dst.GetPrim().CreateRelationship("material:binding").SetTargets([f"/CornPlant/_materials/{mat.GetPath().name}"])
    if collide:
        UsdPhysics.CollisionAPI.Apply(dst.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(dst.GetPrim()).CreateApproximationAttr().Set(collide)


def write_face_colliders(points_w, indices, starts, counts, faces, dst_prefix):
    """One thin convex slab per face (the triangle pushed out +/- COL_HALF_THICK along its normal), so the
    collider follows the thin, curved blade. A single convex hull per segment was 1.3-11 cm thick."""
    for f in faces:
        tri = points_w[indices[starts[f]:starts[f] + counts[f]]]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if np.linalg.norm(n) < 1e-9:                    # degenerate face
            continue
        n = n / np.linalg.norm(n) * COL_HALF_THICK
        pts = np.concatenate([tri + n, tri - n])         # (2 * nv, 3) in the plant frame = body frame
        col = UsdGeom.Mesh.Define(out, f"{dst_prefix}_{f}")
        col.CreatePointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
        nv = len(tri)                                   # faces only matter for display; the hull is cooked from points
        col.CreateFaceVertexCountsAttr().Set(Vt.IntArray([nv, nv]))
        col.CreateFaceVertexIndicesAttr().Set(Vt.IntArray(list(range(nv)) + list(range(2 * nv - 1, nv - 1, -1))))
        col.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)   # not rendered (cameras skip guide prims)
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr().Set("convexHull")


def make_body(path, mass):
    prim = UsdGeom.Xform.Define(out, path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(mass)


def make_joint(name, body0, body1, pos):
    """3-axis rotational spring joint at pos (plant frame); all body frames sit at the plant root."""
    joint = UsdPhysics.Joint.Define(out, f"/CornPlant/joints/{name}")
    joint.CreateBody0Rel().SetTargets([body0])
    joint.CreateBody1Rel().SetTargets([body1])
    p = Gf.Vec3f(*[float(v) for v in pos])
    joint.CreateLocalPos0Attr().Set(p)
    joint.CreateLocalPos1Attr().Set(p)
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    prim = joint.GetPrim()
    for axis in ("transX", "transY", "transZ"):        # locked: low > high
        lim = UsdPhysics.LimitAPI.Apply(prim, axis)
        lim.CreateLowAttr().Set(1.0)
        lim.CreateHighAttr().Set(-1.0)
    for axis in ("rotX", "rotY", "rotZ"):
        lim = UsdPhysics.LimitAPI.Apply(prim, axis)
        lim.CreateLowAttr().Set(-LIMIT_DEG)
        lim.CreateHighAttr().Set(LIMIT_DEG)
        drive = UsdPhysics.DriveAPI.Apply(prim, axis)
        drive.CreateTypeAttr().Set("force")
        drive.CreateTargetPositionAttr().Set(0.0)
        drive.CreateStiffnessAttr().Set(0.0)          # set by the env
        drive.CreateDampingAttr().Set(0.0)


make_body("/CornPlant/stalk", STALK_MASS)
# The articulation root sits on the stalk body (Isaac Lab's fix_root_link needs the root prim to be a rigid body)
stalk = out.GetPrimAtPath("/CornPlant/stalk")
UsdPhysics.ArticulationRootAPI.Apply(stalk)
stalk.ApplyAPI("PhysxArticulationAPI")
stalk.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
report = []
for part in plant_elements.GetChildren():
    name = part.GetName()
    meshes = [p for p in Usd.PrimRange(part) if p.GetTypeName() == "Mesh"]
    if name in DROP_LEAVES:
        report.append(f"{name}: dropped")
        continue
    if not name.startswith("Leaf_"):
        # Roots, silks, ears, tassels, top: on the stalk; only ears collide
        for i, m in enumerate(meshes):
            write_mesh(m, f"/CornPlant/stalk/{name}_{i}", "convexHull" if name.startswith("Ear_") else None)
        continue

    pts = {m: world_points(m)[0] for m in meshes}
    radial = {m: np.linalg.norm(pts[m][:, :2], axis=1) for m in meshes}
    sheaths = [m for m in meshes if radial[m].max() < SHEATH_RADIUS]
    blades = [m for m in meshes if m not in sheaths]
    zmin = min(pts[m][:, 2].min() for m in meshes)

    for i, m in enumerate(sheaths):
        write_mesh(m, f"/CornPlant/stalk/{name}_sheath_{i}", "convexHull")
    if zmin > RIGID_ABOVE or not blades:
        for i, m in enumerate(blades):
            write_mesh(m, f"/CornPlant/stalk/{name}_blade_{i}", None)
        continue

    # Cut the blade(s) into N_SEG segments by the distance of each face's centre from the stalk axis
    r_lo = min(radial[m].min() for m in blades)
    r_hi = max(radial[m].max() for m in blades)
    edges = np.linspace(r_lo, r_hi, N_SEG + 1)
    seg_points = [[] for _ in range(N_SEG)]          # world points used by each segment (for the joints)
    seg_sets = [dict() for _ in range(N_SEG)]        # per blade mesh: set of point indices used by each segment
    for k in range(N_SEG):
        make_body(f"/CornPlant/{name}_s{k}", SEG_MASS)
    for bi, m in enumerate(blades):
        mesh = UsdGeom.Mesh(m)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get(time))
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(time))
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        face_r = np.array([radial[m][indices[s:s + c]].mean() for s, c in zip(starts, counts)])
        face_seg = np.clip(np.searchsorted(edges, face_r, side="right") - 1, 0, N_SEG - 1)
        for k in range(N_SEG):
            faces = np.where(face_seg == k)[0]
            if len(faces) == 0:
                continue
            write_mesh(m, f"/CornPlant/{name}_s{k}/blade{bi}", None, faces)     # visual only
            write_face_colliders(pts[m], indices, starts, counts, faces, f"/CornPlant/{name}_s{k}/col{bi}")
            used = set(np.concatenate([indices[starts[f]:starts[f] + counts[f]] for f in faces]).tolist())
            seg_sets[k][bi] = used
            seg_points[k].append(pts[m][sorted(used)])

    # Joint 0 at the collar: mean of the blade points closest to the stalk
    all_blade = np.concatenate([pts[m] for m in blades])
    all_r = np.concatenate([radial[m] for m in blades])
    collar = all_blade[all_r < r_lo + 0.01].mean(axis=0)
    make_joint(f"{name}_j0", "/CornPlant/stalk", f"/CornPlant/{name}_s0", collar)
    line = f"{name}: collar ({collar[0]:+.3f}, {collar[1]:+.3f}, {collar[2]:.3f})"
    # Joints 1..N-1 at the cut lines: mean of the points shared by neighbouring segments
    for k in range(1, N_SEG):
        shared = []
        for bi, m in enumerate(blades):
            common = seg_sets[k - 1].get(bi, set()) & seg_sets[k].get(bi, set())
            shared += [pts[m][i] for i in common]
        if shared:
            pos = np.mean(shared, axis=0)
        else:                                          # no shared points: closest pair between the segments
            a, b = np.concatenate(seg_points[k - 1]), np.concatenate(seg_points[k])
            d = np.linalg.norm(a[:, None] - b[None], axis=-1)
            i, j = np.unravel_index(np.argmin(d), d.shape)
            pos = (a[i] + b[j]) / 2
        make_joint(f"{name}_j{k}", f"/CornPlant/{name}_s{k - 1}", f"/CornPlant/{name}_s{k}", pos)
        line += f" | j{k} ({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:.3f}) shared {len(shared)}"
    report.append(line)

out.GetRootLayer().Export(OUT)
for line in report:
    print("[BUILD]", line)
n_bending = len([r for r in report if not r.endswith("dropped")])
print(f"[BUILD] {n_bending} bending leaves, {N_SEG * n_bending + 1} bodies, saved {OUT}")
app.close()
