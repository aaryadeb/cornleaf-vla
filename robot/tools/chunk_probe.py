"""Ask a checkpoint for its FULL 50-step action chunk at chosen moments, and see where the close (gripper > 0.5) is
planned. Moments: hover moments from today's trial logs + real demo frames just before the operator's close.
args: <policy_path>   (run with the lerobot061 python, -I not needed: no downloaded code here)"""
import sys, io, glob, numpy as np, torch
from PIL import Image
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
P = sys.argv[1]; R = "/home/administrator/cornleaf-vla/robot/"
cfg = PreTrainedConfig.from_pretrained(P)
policy = get_policy_class(cfg.type).from_pretrained(P).cuda().eval()
pre, post = make_pre_post_processors(policy.config, P, preprocessor_overrides={"device_processor": {"device": "cuda"}})
def img(a):
    a = np.asarray(Image.fromarray(a).resize((512, 384), Image.BILINEAR))
    return torch.from_numpy(a.copy()).permute(2, 0, 1).unsqueeze(0).float().div(255.0).cuda()
def probe(wrist, scene, state, task, n=4):
    firsts, maxes = [], []
    for _ in range(n):
        obs = {"observation.images.wrist": img(wrist), "observation.images.scene": img(scene),
               "observation.state": torch.from_numpy(state.astype(np.float32)).unsqueeze(0).cuda(), "task": [task]}
        with torch.inference_mode():
            ch = policy.predict_action_chunk(pre(obs))                      # (1, 50, 8) normalised
            ch = post(ch[0])                                                  # unnormalise each step
        g = ch[:, 7].float().cpu().numpy()
        k = np.where(g > 0.5)[0]
        firsts.append(int(k[0]) if len(k) else -1); maxes.append(g.max())
    return firsts, max(maxes)
def from_log(name, t):
    d = np.load(R + "logs/" + name + "_exec.npz", allow_pickle=True)
    pt = d["policy_t"] - d["policy_t"][0]; i = int(np.argmin(np.abs(pt[::3][:len(d["scene"])] - t)))
    return d["wrist"][i], d["scene"][i], d["policy_state"][3 * i], str(d["instruction"]), pt[3 * i]
print("policy:", P)
print("first close step in the 50-step chunk (-1 = none), 4 samples each; only steps 0-14 are ever executed")
for name, ts in (() if "--demos_only" in sys.argv else (("20261221_194628_highest", (25, 40, 58)), ("20261221_201424_highest", (30, 58)),
                 ("20261221_201607_lowest", (30, 58)), ("20261221_202214_lowest", (30, 58)),
                 ("20261221_201709_highest", (17, 19)), ("20261221_202506_lowest", (22, 24)))):
    for t in ts:
        w, s, st, task, tt = from_log(name, t)
        f, m = probe(w, s, st, task)
        print(f"  trial {name:26s} t {tt:5.1f}s  first close {f}  max grip {m:.2f}")
for f in sorted(glob.glob(R + "demos/real_start39/episode_00[0-9][0-9].npz"))[20:30]:
    d = np.load(f, allow_pickle=True); g = d["action"][:, 7] > 0.5; c = int(np.argmax(g))
    for back in (30, 10):
        i = c - back
        w = np.asarray(Image.open(io.BytesIO(bytes(d["wrist_jpg"][i])))); s = np.asarray(Image.open(io.BytesIO(bytes(d["scene_jpg"][i]))))
        fr, m = probe(w, s, d["state"][i], str(d["instruction"]))
        print(f"  demo {f[-8:-4]} {back:2d} frames before the operator's close  first close {fr}  max grip {m:.2f}")
