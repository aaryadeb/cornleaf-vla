"""
Copy a LeRobot dataset with the arm targets moved N frames earlier, so the sim targets run as far ahead of the arm as the
real ones do (sim 3 frames, real 10 frames -> shift 7). Pictures, state and gripper column stay the same.
    <lerobot061 python> shift_actions.py <source dataset folder> <new dataset folder> --frames 7
New action at frame t = recorded target pose at t + N (the last one repeated at the end of the episode) + recorded gripper at t.
The open-loop contract replay only works on the UNSHIFTED dataset (the copy has no replay_check.npz for that reason).
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--frames", type=int, default=7)
args = p.parse_args()
if os.path.exists(args.dst):
    raise SystemExit("already exists, not touched: " + args.dst)
shutil.copytree(args.src, args.dst, ignore=shutil.ignore_patterns("replay_check.npz"))
print("[SHIFT] copied", args.src, "->", args.dst, flush=True)


def column(table, name):
    return np.stack(table[name].to_numpy()).astype(np.float32)


# 1. the action column, one episode at a time
feature = {"action": json.load(open(args.src + "/meta/info.json"))["features"]["action"]}
stats = {}                                                   # episode number -> statistics of its new actions
old_stats = {}                                               # same for the old actions, only to check the method below
for f in sorted(glob.glob(args.dst + "/data/**/*.parquet", recursive=True)):
    t = pq.read_table(f)
    ep = t["episode_index"].to_numpy()
    a = column(t, "action")
    new = a.copy()
    for e in np.unique(ep):
        rows = np.where(ep == e)[0]
        if not (np.diff(rows) == 1).all() or e in stats:
            raise SystemExit("episode %d is not in one piece" % e)
        later = np.minimum(np.arange(len(rows)) + args.frames, len(rows) - 1)
        new[rows, :7] = a[rows[later], :7]                   # xyz + quaternion; column 7 = gripper stays
        stats[int(e)] = compute_episode_stats({"action": new[rows]}, feature)
        old_stats[int(e)] = compute_episode_stats({"action": a[rows]}, feature)
    i = t.schema.get_field_index("action")
    col = pa.FixedSizeListArray.from_arrays(pa.array(new.reshape(-1), pa.float32()), 8)
    t = t.set_column(i, t.schema.field(i), col.cast(t.schema.field(i).type))
    pq.write_table(t, f, compression="snappy", row_group_size=2000)

# 2. the statistics per episode
for f in sorted(glob.glob(args.dst + "/meta/episodes/**/*.parquet", recursive=True)):
    t = pq.read_table(f)
    for k in ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"):
        name = "stats/action/" + k
        i = t.schema.get_field_index(name)
        eps = t["episode_index"].to_pylist()
        diff = max(np.abs(np.array(v) - old_stats[e]["action"][k]).max() for e, v in zip(eps, t[name].to_pylist()))
        if diff > 1e-4:
            raise SystemExit("my statistics do not reproduce the stored ones: %s off by %g" % (name, diff))
        field = t.schema.field(i)
        t = t.set_column(i, field, pa.array([stats[e]["action"][k].tolist() for e in eps], field.type))
    pq.write_table(t, f, compression="snappy")

# 3. the statistics of the whole dataset (used to normalize in training)
f = args.dst + "/meta/stats.json"
s = json.load(open(f))
old = aggregate_stats([old_stats[e] for e in sorted(old_stats)])["action"]
diff = max(np.abs(np.array(s["action"][k]) - old[k]).max() for k in s["action"])
if diff > 1e-4:
    raise SystemExit("my statistics do not reproduce the stored stats.json: off by %g" % diff)
s["action"] = {k: v.tolist() for k, v in aggregate_stats([stats[e] for e in sorted(stats)])["action"].items()}
json.dump(s, open(f, "w"), indent=4)
print("[SHIFT] %d episodes, targets %d frames earlier, gripper unchanged, statistics redone" % (len(stats), args.frames))
