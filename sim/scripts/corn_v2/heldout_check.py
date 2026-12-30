"""
Offline check of trained policies on real demos they were NOT trained on (the ~10 held-out ones). Nothing moves.
The demo is played back; every few frames the policy sees the recorded pictures + state and predicts its next 50 actions,
which are compared with what the operator did.

    <lerobot061 python> heldout_check.py --policy <.../pretrained_model> [<second one> ...] --demos <folder or npz files>

Per checkpoint:
  off path       cm from the predicted targets (the 15 steps that would be executed) to the nearest point of the operator's
                 path: is the arm sent to the right place, whatever the speed
  target error   cm / deg to the operator's target at the same moment, so being faster or slower counts as error too
                 ("stay" = the same number for a policy that just keeps the current target)
  close          the policy re-plans every 15 steps, as on the robot; it "closes" at the first 3 close commands in a row
                 (as policy_server.py --latch 3). Only plans made before the operator's close count, so it cannot copy the
                 closed gripper it sees. good = the arm was within --near cm of where the operator closed, early = farther
                 away, never = no close (run 10 on the robot)
Low errors do not prove that the policy grasps; a high error or many "never" / "early" say: do not take it to the robot.
"""
import argparse
import glob
import io
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

RUN = 15            # steps executed of each predicted chunk
LATCH = 3           # close commands in a row that count as a close

p = argparse.ArgumentParser()
p.add_argument("--policy", nargs="+", required=True)
p.add_argument("--demos", nargs="+", required=True)
p.add_argument("--resize", type=int, nargs=2, default=(512, 384), metavar=("W", "H"))
p.add_argument("--every", type=int, default=5, help="predict at every Nth frame (15 must be a multiple of it)")
p.add_argument("--near", type=float, default=2.0, help="cm: a close this near to the operator's closing position is good")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="", help="also save the numbers per demo as json")
args = p.parse_args()
assert RUN % args.every == 0, "--every must divide 15"


def picture(x):
    """Same steps as to_lerobot.py: JPEG -> RGB -> PIL bilinear to the training size."""
    im = Image.open(io.BytesIO(bytes(x))).convert("RGB") if not isinstance(x, np.ndarray) else Image.fromarray(x)
    return np.asarray(im.resize(tuple(args.resize), Image.BILINEAR)) if im.size != tuple(args.resize) else np.asarray(im)


def load(path):
    """One demo -> the moments at which the policy is asked (up to the operator's close)."""
    z = np.load(path, allow_pickle=True)          # our own files: real demos keep JPEG bytes as objects
    action, state = z["action"].astype(np.float32), z["state"].astype(np.float32)
    closed = action[:, 7] > 0.5
    if not closed.any():
        print("[HELDOUT] skipped, no close:", path)
        return None
    c = int(np.argmax(closed))
    t = np.arange(0, c + 1, args.every)
    w, s = (z["wrist_jpg"], z["scene_jpg"]) if "wrist_jpg" in z.files else (z["wrist"], z["scene"])
    return {"name": os.path.basename(path)[:-4], "task": str(z["instruction"]), "action": action, "state": state, "c": c, "t": t,
            "wrist": np.stack([picture(w[i]) for i in t]), "scene": np.stack([picture(s[i]) for i in t])}


def angle(q1, q2):
    q1, q2 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True), q2 / np.linalg.norm(q2, axis=-1, keepdims=True)
    return np.degrees(2 * np.arccos(np.clip(np.abs((q1 * q2).sum(-1)), 0, 1)))


def predict(policy, pre, post, d):
    """Predicted chunks (moments, 50, 8) for one demo."""
    out = []
    for i in range(0, len(d["t"]), args.batch):
        img = lambda a: torch.from_numpy(a[i:i + args.batch].copy()).permute(0, 3, 1, 2).float().div(255.0).cuda()
        obs = {"observation.images.wrist": img(d["wrist"]), "observation.images.scene": img(d["scene"]),
               "observation.state": torch.from_numpy(d["state"][d["t"][i:i + args.batch]]).cuda()}
        obs["task"] = [d["task"]] * len(obs["observation.state"])
        with torch.inference_mode():
            ch = policy.predict_action_chunk(pre(obs))
            n, k = ch.shape[:2]
            out.append(post(ch.reshape(n * k, -1)).float().cpu().numpy().reshape(n, k, -1))
    return np.concatenate(out)


def score(d, chunks):
    a, c, t = d["action"], d["c"], d["t"]
    ahead = np.minimum(t[:, None] + np.arange(RUN), len(a) - 1)               # recorded actions at the executed steps
    use = ahead < c                                                          # only before the operator's close
    pos = np.linalg.norm(chunks[:, :RUN, :3] - a[ahead, :3], axis=-1) * 100
    rot = angle(chunks[:, :RUN, 3:7], a[ahead, 3:7])
    path = a[:c + 1, :3]
    off = np.linalg.norm(chunks[:, :RUN, None, :3] - path[None, None], axis=-1).min(-1) * 100
    now = a[np.maximum(t - 1, 0)][:, None]                                    # the target sent just before this moment
    stay = np.linalg.norm(now[..., :3] - a[ahead, :3], axis=-1) * 100
    end = d["state"][c, 7:10]
    closes = []
    for first in range(0, RUN, args.every):                                  # the same demo, re-planning at shifted moments
        when, row = None, 0
        for i in np.where((t >= first) & ((t - first) % RUN == 0))[0]:
            for k in range(RUN):
                row = row + 1 if chunks[i, k, 7] > 0.5 else 0
                if row == LATCH:
                    when = int(t[i] + k)
                    break
            if when is not None:
                break
        if when is None:
            closes.append({"kind": "never"})
        else:
            far = float(np.linalg.norm(d["state"][min(when, c), 7:10] - end) * 100)
            closes.append({"kind": "good" if far <= args.near else "early", "cm": round(far, 1), "s": round((when - c) / 30.0, 2)})
    return {"demo": d["name"], "task": d["task"], "off_cm": float(off[use].mean()), "pos_cm": float(pos[use].mean()), "rot_deg": float(rot[use].mean()),
            "stay_cm": float(stay[use].mean()), "closes": closes}


files = [f for x in args.demos for f in (sorted(glob.glob(os.path.join(x, "episode_*.npz"))) if os.path.isdir(x) else [x])]
demos = [d for d in map(load, files) if d]
print("[HELDOUT] %d demos, %d moments each checkpoint; make sure none of them is in the training set" % (len(demos), sum(len(d["t"]) for d in demos)), flush=True)
results = {}
for path in args.policy:
    t0 = time.time()
    cfg = PreTrainedConfig.from_pretrained(path)
    policy = get_policy_class(cfg.type).from_pretrained(path).cuda().eval()
    pre, post = make_pre_post_processors(policy.config, path, preprocessor_overrides={"device_processor": {"device": "cuda"}})
    torch.manual_seed(args.seed)                                             # same random start for every checkpoint
    r = results[path] = [score(d, predict(policy, pre, post, d)) for d in demos]
    print("\n[HELDOUT]", path)
    for x in r:
        print("  %-14s %-8s off path %4.1f cm | target error %4.1f cm (stay %4.1f) %5.1f deg | close: %s" % (
            x["demo"], x["task"].split()[2], x["off_cm"], x["pos_cm"], x["stay_cm"], x["rot_deg"],
            ", ".join(k["kind"] if k["kind"] == "never" else "%s %+.1f s %.1f cm" % (k["kind"], k["s"], k["cm"]) for k in x["closes"])))
    for word in ("lowest", "highest", ""):
        g = [x for x in r if word in x["task"]]
        if g:
            kinds = [k["kind"] for x in g for k in x["closes"]]
            print("  %-8s %2d demos | off path %.2f cm | target error %.2f cm (stay %.2f), %.1f deg | close good %d / early %d / never %d of %d" % (
                word or "ALL", len(g), np.mean([x["off_cm"] for x in g]), np.mean([x["pos_cm"] for x in g]), np.mean([x["stay_cm"] for x in g]), np.mean([x["rot_deg"] for x in g]),
                kinds.count("good"), kinds.count("early"), kinds.count("never"), len(kinds)))
    print("  (%.0f s)" % (time.time() - t0), flush=True)
    del policy
    torch.cuda.empty_cache()
if args.out:
    json.dump(results, open(args.out, "w"), indent=1)
