"""
lerobot-train for Windows without Developer Mode. LeRobot 0.6.1 makes a `checkpoints/last` symlink after EVERY
checkpoint; without symlink rights that raises WinError 1314 and stops training at the first checkpoint. This
wrapper replaces that one function so it writes `checkpoints/last_step.txt` instead, then runs lerobot-train
unchanged. Same arguments as lerobot-train:

    C:/Users/deb8/AppData/Local/miniconda3/envs/lerobot061/python.exe C:/IsaacLab/scripts/corn_v2/lerobot_train_win.py \
        --policy.type=act --dataset.repo_id=... (as for lerobot-train)

Optional, SmolVLA only: set the environment variable SMOLVLA_LM_LR (e.g. 2e-5) to train the language model
(vlm_with_expert.vlm.*, with --policy.train_expert_only=false) at that peak learning rate while everything else
keeps --policy.optimizer_lr. The LR scheduler multiplies each group's own rate, so both follow the same schedule.
"""

import os

import lerobot.scripts.lerobot_train as lerobot_train
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def write_last_step(checkpoint_dir):
    (checkpoint_dir.parent / "last_step.txt").write_text(checkpoint_dir.name)


def smolvla_two_lr_groups(self):
    lm, rest = [], []
    for name, p in self.named_parameters():
        if "vlm_with_expert.vlm." in name:
            lm.append(p)
        else:
            rest.append(p)
    lm_lr = float(os.environ["SMOLVLA_LM_LR"])
    n_lm = sum(p.numel() for p in lm if p.requires_grad)
    n_rest = sum(p.numel() for p in rest if p.requires_grad)
    print(f"[TRAIN_WIN] language model group: {n_lm / 1e6:.0f}M trainable at lr {lm_lr}; rest: {n_rest / 1e6:.0f}M trainable at the default lr", flush=True)
    return [{"params": rest}, {"params": lm, "lr": lm_lr}]   # a group without "lr" uses --policy.optimizer_lr


lerobot_train.update_last_checkpoint = write_last_step   # lerobot_train imported it by name, so patch it there
if os.environ.get("SMOLVLA_LM_LR"):
    SmolVLAPolicy.get_optim_params = smolvla_two_lr_groups

if __name__ == "__main__":
    lerobot_train.main()
