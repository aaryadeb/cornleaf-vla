"""Summarise real trials: EE path (sim EE frame, arm base), gripper output, latch time, stall (joints frozen)."""
import glob, json, sys, numpy as np
R = "/home/administrator/cornleaf-vla/robot/logs/"
T9 = {"201640":"t1 L nolatch","203519":"t2 H nolatch","204055":"t3 L nolatch","204546":"t4 H nolatch","204751":"t5 L nolatch",
      "205446":"t6 H","205807":"t7 L","210236":"t8 H","210837":"t9 L","211421":"t10 H left","211754":"t11 L left",
      "212105":"t12 H rot","212248":"t13 L rot","212904":"t14 H rot45","213138":"t15 L rot45","213623":"t16 H rot90","213857":"t17 L rot90"}
files = sorted(glob.glob(R + "20261218_2*_exec.npz")) + sorted(glob.glob(R + "20261221_*_exec.npz"))
print(f"{'trial':16s} {'lab':3s} {'run':4s} {'zmin':>5s} {'zmax':>5s} {'t@zmin':>6s} {'xy@end':>13s} {'z@end':>5s} {'grip>0.5 first':>14s} {'gmax':>5s} {'path m':>6s} {'stall@':>6s} stop")
for f in files:
    d = np.load(f, allow_pickle=True); key = f.split("_")[-3]
    name = T9.get(key, ("r10 " + str(d["instruction"])[:7] + " " + key) if "20261221" in f else key)
    run = "10" if "cotrain75" in str(d["policy"]) else "9"
    t = d["policy_t"] - d["policy_t"][0]; s = d["policy_state"]; a = d["policy_action"]
    p = s[:, 7:10]; j = s[:, :6]
    g = a[:, 7]; gi = np.where(g > 0.5)[0]
    # stall: joints unchanged (< 0.01 deg) over the last >= 2 s
    dj = np.abs(np.diff(j, axis=0)).max(1) < np.radians(0.01)
    stall = ""
    if dj[-1]:
        k = len(dj) - 1
        while k > 0 and dj[k - 1]: k -= 1
        if t[-1] - t[k] > 3 and str(d["stop_reason"]).startswith("time"): stall = f"{t[k]:.1f}"
    iz = int(np.argmin(p[:, 2]))
    path = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    print(f"{name:16s} {str(d['label']):3s} {run:4s} {p[:,2].min():5.2f} {p[:,2].max():5.2f} {t[iz]:6.1f} {p[-1,0]:6.2f},{p[-1,1]:5.2f} {p[-1,2]:5.2f} "
          f"{(f'{t[gi[0]]:.1f}' if len(gi) else '-'):>14s} {g.max():5.2f} {path:6.2f} {stall:>6s} {str(d['stop_reason'])[:30]}")
