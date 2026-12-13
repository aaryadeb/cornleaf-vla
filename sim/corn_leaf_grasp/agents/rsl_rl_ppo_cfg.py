# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class CornLeafGraspPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32          # was 16
    max_iterations = 5000
    save_interval = 500
    experiment_name = "corn_leaf_grasp"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5,         # was 0.1 — better starting exploration
        actor_hidden_dims=[128, 64],
        critic_hidden_dims=[128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,        # was 0.5 — critic needs more weight to keep up
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,         # was 0.0001 — prevents entropy collapse
        num_learning_epochs=8,      # was 5 — critic keeps up with policy
        num_mini_batches=4,        # was 8
        learning_rate=5e-5,         # was 1e-4 — prevents value loss oscillation
        schedule="adaptive",        # was fixed — auto-adjusts lr based on KL divergence
        gamma=0.95,                 # was 0.99 — keeps returns bounded with 15s episodes
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=0.3,          # was 0.5 — tighter clipping for stability
    )
