"""Real demos: what happens before the close? (timing, hovering, target lead, regrasps)."""
import glob, numpy as np
EXCL = {"0005", "0013", "0050"}
rows = []
for f in sorted(glob.glob("/home/administrator/cornleaf-vla/robot/demos/real_start39/episode_*.npz")):
    if f[-8:-4] in EXCL: continue
    d = np.load(f, allow_pickle=True)
    a = d["action"]; s = d["state"]; ins = "L" if "lowest" in str(d["instruction"]) else "H"
    g = a[:, 7] > 0.5
    c = int(np.argmax(g)) if g.any() else -1
    reopen = int((np.diff(g.astype(int)) == -1).sum())
    p = s[:, 7:10]
    sp = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] * 30          # EE speed m/s
    still = 0                                                                # frames of near-stillness right before the close
    k = c - 1
    while k > 0 and sp[k] < 0.01: still += 1; k -= 1                        # < 1 cm/s
    lead = np.linalg.norm(a[:, :3] - p, axis=1) * 100                        # target - EE, cm
    rows.append((ins, len(a), c, still, sp[max(0, c - 60):c].mean() * 100, lead[:c].mean(), lead[max(0, c - 60):c].mean(), reopen, p[c, 2]))
r = np.array([x[1:] for x in rows], float); ins = np.array([x[0] for x in rows])
def q(v): return "median %.2f  p10 %.2f  p90 %.2f" % (np.median(v), np.percentile(v, 10), np.percentile(v, 90))
print("episodes", len(r), "(H %d, L %d)" % ((ins == "H").sum(), (ins == "L").sum()))
print("frames per demo           ", q(r[:, 0]))
print("first close at (s)        ", q(r[:, 1] / 30))
print("still (<1 cm/s) right before close (s)", q(r[:, 2] / 30))
print("EE speed, 2 s before close (cm/s)     ", q(r[:, 3]))
print("target lead before close, all (cm)    ", q(r[:, 4]))
print("target lead, 2 s before close (cm)    ", q(r[:, 5]))
print("demos that reopen after a close: %d" % (r[:, 6] > 0).sum())
print("closed frames kept per demo after trim: 83 of ~%d -> closed fraction ~%.0f %%" % (np.median(r[:, 1] + 83), 100 * 83 / np.median(r[:, 1] + 83)))
for i in ("H", "L"):
    m = ins == i; print(i, "close z", q(r[m, 7]))
