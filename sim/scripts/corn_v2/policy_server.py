"""
Policy server for sim evaluation. Runs in the lerobot061 env, loads a trained LeRobot checkpoint (ACT or SmolVLA) and
answers one action per request from scripted_expert.py --policy_port (Isaac Lab env). Uses Python's built-in
multiprocessing.connection on localhost, so neither env needs an extra package.

Usage:
    C:/Users/deb8/AppData/Local/miniconda3/envs/lerobot061/python.exe scripts/corn_v2/policy_server.py \
        --policy_path "C:/Claude Code/outputs/act_cornleaf_v2_lowest/checkpoints/015000/pretrained_model"
    then, in another shell:
    .\isaaclab.bat -p scripts\corn_v2\scripted_expert.py --headless --policy_port 5600 --attempts 20 --instruction lowest

Messages: "reset" -> checkpoint path + n_action_steps (clears the policy's action queue; the eval logs the reply, so
it shows which checkpoint it really talked to); an observation dict -> 8 float32 action bytes.
"""

import argparse
import time
from multiprocessing.connection import Listener

import numpy as np
import torch
from PIL import Image

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

def to_image(raw, shape, size=None):
    """uint8 HWC bytes -> float (1, 3, H, W) in 0..1, as LeRobot's video decoder gives it during training.
    size = (W, H): downscale first, with the same PIL bilinear as to_lerobot.py --resize."""
    img = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    if size:
        img = np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR))
    return torch.from_numpy(img.copy()).permute(2, 0, 1).unsqueeze(0).float().div(255.0).cuda()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_path", required=True, help=".../checkpoints/<step>/pretrained_model")
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--n_action_steps", type=int, default=0,
                        help="override how many actions of each predicted chunk are run before predicting again (0 = as trained)")
    parser.add_argument("--clients", type=int, default=0,
                        help="exit after this many eval runs have connected and finished (0 = run until stopped)")
    parser.add_argument("--resize", type=int, nargs=2, default=None, metavar=("W", "H"),
                        help="downscale both camera images to W x H (checkpoints trained on a to_lerobot.py --resize dataset)")
    parser.add_argument("--latch", type=int, default=0,
                        help="grasp latch: after this many consecutive close commands (gripper > 0.5), keep answering that "
                             "last pose with the gripper fully closed until the next reset (0 = off). The demos close once and hold still.")
    args = parser.parse_args()
    size = tuple(args.resize) if args.resize else None

    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    policy = get_policy_class(cfg.type).from_pretrained(args.policy_path).cuda().eval()
    if args.n_action_steps:
        policy.config.n_action_steps = args.n_action_steps
        policy.reset()                        # the action queue is sized from n_action_steps
    print(f"[SERVER] n_action_steps {policy.config.n_action_steps}, resize {size}, latch {args.latch}", flush=True)
    preprocess, postprocess = make_pre_post_processors(
        policy.config, args.policy_path, preprocessor_overrides={"device_processor": {"device": "cuda"}}
    )
    print(f"[SERVER] {cfg.type} loaded from {args.policy_path}", flush=True)

    with Listener(("localhost", args.port), authkey=b"cornleaf") as listener:   # fails here if the port is taken
        print(f"[SERVER] listening on localhost:{args.port}", flush=True)
        for _ in range(args.clients) if args.clients else iter(int, 1):         # iter(int, 1) = forever
            conn = listener.accept()
            print("[SERVER] client connected", flush=True)
            n, t_total = 0, 0.0
            n_close, latched = 0, None
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, ConnectionResetError):   # client finished (Windows reports a reset)
                    break
                if msg == "reset":
                    policy.reset()
                    n_close, latched = 0, None        # grasp latch state, per episode
                    conn.send(f"{args.policy_path} n_action_steps={policy.config.n_action_steps} latch={args.latch}")   # client logs it
                    continue
                if latched is not None:               # latched: hold the pose, gripper closed, no more inference
                    conn.send(latched.tobytes())
                    n += 1
                    continue
                t0 = time.time()
                shape = msg.get("image_shape", (256, 256, 3))     # older eval clients sent 256x256 without a shape
                obs = {
                    "observation.images.wrist": to_image(msg["wrist"], shape, size),
                    "observation.images.scene": to_image(msg["scene"], shape, size),
                    "observation.state": torch.from_numpy(np.frombuffer(msg["state"], dtype=np.float32).copy()).unsqueeze(0).cuda(),
                    "task": [msg["task"]],
                }
                with torch.inference_mode():
                    action = postprocess(policy.select_action(preprocess(obs)))
                act = action[0].float().cpu().numpy().astype(np.float32)
                if args.latch:
                    n_close = n_close + 1 if act[7] > 0.5 else 0
                    if n_close >= args.latch:
                        latched = act.copy()
                        latched[7] = 1.0
                        print(f"[SERVER] grasp latched after {n} actions", flush=True)
                conn.send(act.tobytes())
                n += 1
                t_total += time.time() - t0
                if n % 300 == 0:
                    print(f"[SERVER] {n} actions, mean {1000 * t_total / n:.1f} ms per request", flush=True)
            print(f"[SERVER] client disconnected after {n} actions", flush=True)
