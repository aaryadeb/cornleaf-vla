"""Which run 9 trial started with the plant most like today's? Compare frame-0 scene images (plant region, left 60%)."""
import glob, zipfile, io, numpy as np, cv2
R = "/home/administrator/cornleaf-vla/robot/logs/"
def first_scene(f):
    with zipfile.ZipFile(f) as z:
        with z.open("scene.npy") as fh:
            ver = np.lib.format.read_magic(fh); shape, fo, dt = np.lib.format._read_array_header(fh, ver)
            n = int(np.prod(shape[1:])); return np.frombuffer(fh.read(n), dt).reshape(shape[1:])
def feat(im):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2HSV); m = ((g[..., 0] > 25) & (g[..., 0] < 90) & (g[..., 1] > 60)).astype(np.float32)
    return cv2.resize(m[:, :400], (100, 120), interpolation=cv2.INTER_AREA)   # leaf (green) mask, plant side
today = feat(first_scene(R + "20261221_194628_highest_exec.npz"))
rows = []
for f in sorted(glob.glob(R + "20261218_2*_exec.npz")):
    m = feat(first_scene(f)); iou = (np.minimum(m, today).sum() / np.maximum(m, today).sum())
    rows.append((iou, f.split("/")[-1][:15]))
for iou, n in sorted(rows, reverse=True): print(f"{n}  leaf-mask IoU {iou:.2f}")
