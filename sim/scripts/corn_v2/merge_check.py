"""Check a merged co-training set against its parts: merge_check.py <sim unshifted> <sim shift7> <real> <merged>
Numbers must be identical, the statistics must cover everything, and some video frames must show the right picture."""
import glob
import json
import sys

import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def table(root):
    t = [pq.read_table(f) for f in sorted(glob.glob(root + "/data/**/*.parquet", recursive=True))]
    col = lambda c: np.concatenate([np.stack(x[c].to_numpy()) for x in t])
    return {c: col(c) for c in ("action", "observation.state", "episode_index", "task_index")}


def main():
    raw, sim, real, merged = [table(r) for r in sys.argv[1:5]]
    bad = 0

    def check(what, ok):
        nonlocal bad
        bad += not ok
        print("[MERGE]", "ok  " if ok else "FAIL", what, flush=True)

    # 1. shift: target at t = recorded one at t + 7, gripper unchanged
    good = True
    for e in np.unique(raw["episode_index"]):
        a, b = raw["action"][raw["episode_index"] == e], sim["action"][sim["episode_index"] == e]
        later = np.minimum(np.arange(len(a)) + 7, len(a) - 1)
        good &= len(a) == len(b) and np.array_equal(b[:, :7], a[later, :7]) and np.array_equal(b[:, 7], a[:, 7])
    check("sim targets are shifted by exactly 7 frames, gripper unchanged", good)
    # 2. merge: sim rows then real rows
    n, ns = len(sim["action"]), int(sim["episode_index"].max()) + 1
    for c in ("action", "observation.state"):
        check(c + " identical to the parts", np.array_equal(merged[c], np.concatenate([sim[c], real[c]])))
    check("episode numbers: sim 0-%d, real %d-%d" % (ns - 1, ns, merged["episode_index"].max()),
          np.array_equal(merged["episode_index"], np.concatenate([sim["episode_index"], real["episode_index"] + ns])))
    check("all numbers finite", bool(np.isfinite(merged["action"]).all() and np.isfinite(merged["observation.state"]).all()))
    # 3. statistics
    s = json.load(open(sys.argv[4] + "/meta/stats.json"))
    for c in ("action", "observation.state"):
        x = merged[c].astype(np.float64)
        d = max(np.abs(np.array(s[c]["mean"]) - x.mean(0)).max(), np.abs(np.array(s[c]["std"]) - x.std(0)).max())
        check("statistics of %s match (off by %.1e)" % (c, d), d < 1e-3)
    # 4. loads in LeRobot, right text and pictures (both parts, 12 random frames)
    sets = [LeRobotDataset("aarya/" + r.split("/")[-1], root=r) for r in sys.argv[2:5]]
    check("LeRobot: %d episodes, %d frames" % (sets[2].num_episodes, sets[2].num_frames), sets[2].num_frames == n + len(real["action"]))
    rng, worst, texts = np.random.default_rng(0), 0.0, True
    for part, offset in ((sets[0], 0), (sets[1], n)):
        for i in rng.integers(0, part.num_frames, 6):
            a, b = part[int(i)], sets[2][int(i) + offset]
            texts &= a["task"] == b["task"]
            for cam in ("wrist", "scene"):
                k = "observation.images." + cam
                worst = max(worst, float((a[k] - b[k]).abs().mean()) * 255)
    check("instructions match", texts)
    check("pictures match (worst difference %.2f of 255)" % worst, worst < 0.5)
    real_share = [k * len(real["action"]) / (k * len(real["action"]) + n) for k in (1, 2, 3, 4)]
    print("[MERGE] real share of the frames when each real demo counts 1x 2x 3x 4x:", ", ".join("%.0f%%" % (100 * r) for r in real_share))
    print("[MERGE] COTRAIN_REAL_FROM=%d" % ns, "| ALL CHECKS OK" if not bad else "| %d CHECKS FAILED" % bad, flush=True)
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
