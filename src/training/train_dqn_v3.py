
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import random
from collections import deque
from pathlib import Path

import numpy as np
import yaml

# ── path setup so script works as module or direct run ───────────────────────
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.envs.drone_continuous_env import DroneContinuousEnv, WorldConfig
from src.envs.curriculum_wrapper   import CurriculumWrapper
from src.agents.dqn_agent          import DQNAgent


# ── heuristic agent (for warm-start) ─────────────────────────────────────────

def heuristic_action(obs: np.ndarray) -> int:
    """
    Simple greedy heuristic: move toward goal using rel_gx (obs[14]) / rel_gy (obs[15]).
    Picks dominant axis. Used only during warm-start phase to seed replay buffer.
    """
    rel_gx = float(obs[14])
    rel_gy = float(obs[15])
    if abs(rel_gx) >= abs(rel_gy):
        return 3 if rel_gx > 0 else 2   # RIGHT or LEFT
    else:
        # gy is (goal_y - drone_y) / H. positive = goal is above drone
        return 0 if rel_gy > 0 else 1   # UP or DOWN


# ── training ──────────────────────────────────────────────────────────────────

def train(cfg: dict, resume_path: str | None = None):
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)

    # ── build environment ─────────────────────────────────────────────────────
    env_cfg  = cfg.get("env", {})
    world    = WorldConfig()   # default: 100×100, start=(5,95), goal=(90,10)

    base_env = DroneContinuousEnv(
        world_config = world,
        max_steps    = env_cfg.get("max_steps",   800),
        goal_radius  = env_cfg.get("goal_radius", 10.0),
        seed         = seed,
    )

    cur_cfg = cfg.get("curriculum", {})
    env = CurriculumWrapper(
        base_env,
        success_threshold        = cur_cfg.get("success_threshold", 0.70),
        success_window           = cur_cfg.get("success_window", 200),
        stage_episode_thresholds = cur_cfg.get("stage_episode_thresholds",
                                               [0, 500, 1500, 3000, 6000]),
        verbose=True,
    )

    # ── build agent ───────────────────────────────────────────────────────────
    net_cfg  = cfg.get("network", {})
    rep_cfg  = cfg.get("replay", {})
    trn_cfg  = cfg.get("training", {})
    exp_cfg  = cfg.get("exploration", {})

    agent = DQNAgent(
        obs_dim          = DroneContinuousEnv.OBS_DIM,
        n_actions        = DroneContinuousEnv.NUM_ACTIONS,
        hidden           = net_cfg.get("hidden_sizes", [256, 256]),
        lr               = trn_cfg.get("lr",           3e-4),
        gamma            = trn_cfg.get("gamma",        0.99),
        tau              = trn_cfg.get("tau",           0.005),
        eps_start        = exp_cfg.get("eps_start",    0.30),
        eps_end          = exp_cfg.get("eps_end",      0.05),
        eps_decay        = exp_cfg.get("eps_decay",    0.9995),
        buffer_capacity  = rep_cfg.get("capacity",     100_000),
        batch_size       = rep_cfg.get("batch_size",   256),
        learning_starts  = rep_cfg.get("learning_starts", 1_000),
        grad_clip        = trn_cfg.get("grad_clip",    10.0),
    )

    # ── resume from checkpoint ────────────────────────────────────────────────
    if resume_path and Path(resume_path).exists():
        print(f"\nResuming from {resume_path}")
        agent.load(resume_path)
    else:
        # auto-detect best.pt in checkpoint dir
        ckpt_dir = Path(cfg.get("logging", {}).get("checkpoint_dir",
                                                   "checkpoints/dqn_v3/"))
        auto_best = ckpt_dir / "best.pt"
        if auto_best.exists():
            print(f"\nAuto-loading {auto_best}")
            agent.load(str(auto_best))
        else:
            print("\nNo checkpoint found — starting fresh.")

    # Force epsilon reset — the loaded checkpoint was trained on the OLD sparse
    # reward, so its Q-values don't transfer. We need full re-exploration.
    forced_eps = exp_cfg.get("eps_start", 0.80)
    agent.eps = forced_eps
    print(f"  Epsilon reset to {forced_eps:.3f} (old checkpoint Q-values not reusable)")

    # ── logging setup ─────────────────────────────────────────────────────────
    log_cfg    = cfg.get("logging", {})
    ckpt_dir   = Path(log_cfg.get("checkpoint_dir", "checkpoints/dqn_v3/"))
    results_dir = Path(log_cfg.get("results_dir",   "results/dqn_v3/"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = results_dir / "training_log.csv"
    csv_file = open(log_path, "w", newline="", encoding="utf-8")
    writer   = csv.writer(csv_file)
    writer.writerow([
        "episode", "ep_return", "ep_steps", "success", "collision",
        "timeout", "epsilon", "loss_mean", "lr", "curriculum_stage",
        "rolling_success_200",
    ])

    # ── training loop config ──────────────────────────────────────────────────
    n_episodes    = trn_cfg.get("n_episodes",    8000)
    log_interval  = log_cfg.get("log_interval",  100)
    save_interval = log_cfg.get("save_interval", 500)

    # heuristic warm-start: first N episodes blend heuristic + random
    WARMSTART_EPS   = 300    # episodes to do warm-start
    HEURISTIC_PROB  = 0.70   # probability of heuristic vs random during warm-start

    best_rolling = 0.0
    rolling_buf  = deque(maxlen=200)
    loss_buf     = deque(maxlen=100)

    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"  V3 Training — {n_episodes} episodes target")
    print(f"  Device: {agent.device}  |  Warmstart: {WARMSTART_EPS} eps")
    print(f"{'='*60}\n")

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()
        ep_return = 0.0
        ep_steps  = 0
        ep_losses = []

        while True:
            # warm-start: pure heuristic + small random noise
            if ep <= WARMSTART_EPS:
                if random.random() < HEURISTIC_PROB:
                    action = heuristic_action(obs)
                else:
                    action = env.action_space.sample()
            else:
                # heuristic-guided epsilon-greedy:
                # when epsilon fires, use heuristic (not random) so exploration is useful
                if random.random() < agent.eps:
                    action = heuristic_action(obs)
                else:
                    action = agent.act(obs, deterministic=True)

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.push(obs, action, reward, next_obs, float(done))
            loss = agent.learn()
            if loss is not None:
                ep_losses.append(loss)

            ep_return += reward
            ep_steps  += 1
            obs = next_obs

            if done:
                break

        # post-episode updates
        if ep > WARMSTART_EPS:
            agent.decay_epsilon()

        success   = info.get("success",   False)
        collision = info.get("collision", False)
        timeout   = info.get("timeout",   False)
        stage     = info.get("curriculum_stage", env.stage)
        rolling   = info.get("rolling_success",  0.0)

        rolling_buf.append(float(success))
        loss_mean = np.mean(ep_losses) if ep_losses else 0.0
        if ep_losses:
            loss_buf.append(loss_mean)

        # save best model
        current_rolling = np.mean(rolling_buf)
        if current_rolling > best_rolling and len(rolling_buf) >= 50:
            best_rolling = current_rolling
            agent.save(str(ckpt_dir / "best.pt"))

        # periodic checkpoint
        if ep % save_interval == 0:
            agent.save(str(ckpt_dir / f"ep{ep}.pt"))

        # CSV log
        writer.writerow([
            ep,
            round(ep_return, 4),
            ep_steps,
            int(success),
            int(collision),
            int(timeout),
            round(agent.eps, 5),
            round(loss_mean, 6),
            f"{agent.optimizer.param_groups[0]['lr']:.2e}",
            stage,
            round(current_rolling, 4),
        ])
        csv_file.flush()

        # console log
        if ep % log_interval == 0:
            elapsed = time.time() - t0
            print(
                f"ep={ep:5d} | ret={ep_return:7.1f} | "
                f"suc={current_rolling:.2f} | "
                f"stage={stage} | eps={agent.eps:.3f} | "
                f"loss={np.mean(loss_buf) if loss_buf else 0:.3f} | "
                f"t={elapsed:.0f}s"
            )

            # early stopping at target
            if current_rolling >= 0.90 and ep >= 500:
                print(f"\n  ✓ Target 90% success reached at episode {ep}!")
                print(f"  Best model saved to {ckpt_dir}/best.pt")
                break

    csv_file.close()
    agent.save(str(ckpt_dir / "final.pt"))
    print(f"\nTraining complete. Best rolling success: {best_rolling:.2%}")
    print(f"Checkpoints → {ckpt_dir}")
    print(f"Logs        → {log_path}")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dqn_config_v3.yaml")
    ap.add_argument("--resume", default=None,
                    help="Path to checkpoint to resume from")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train(cfg, resume_path=args.resume)