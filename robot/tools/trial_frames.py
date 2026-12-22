"""Frame strips: scene (top) + wrist (bottom) at given times, for one log. args: log.npz out.png t1 t2 ..."""
import sys, numpy as np, cv2
d = np.load(sys.argv[1], allow_pickle=True); out = sys.argv[2]; ts = [float(x) for x in sys.argv[3:]]
t = (d["policy_t"] - d["policy_t"][0])[::3][:len(d["scene"])]
p = d["policy_state"][::3, 7:10]; g = d["policy_action"][::3, 7]
cols = []
for tt in ts:
    i = int(np.argmin(np.abs(t - tt)))
    sc = cv2.resize(d["scene"][i], (320, 240)); wr = cv2.resize(d["wrist"][i], (320, 240))
    col = cv2.cvtColor(np.vstack([sc, wr]), cv2.COLOR_RGB2BGR)
    cv2.putText(col, f"t {t[i]:.1f}s z {p[i,2]:.2f} g {g[i]:.2f}", (5, 20), 0, 0.55, (0, 0, 255), 2)
    cols.append(col)
cv2.imwrite(out, np.hstack(cols))
