"""
bayes_tune.py — Bayesian hyperparameter optimisation for DQN using Optuna.

Tunes: learning_rate, batch_size, epsilon_decay, tau (EMA soft update rate).
Each trial runs 500 training episodes and reports rolling success rate as objective.

Usage:
    python -m src.scripts.bayes_tune --trials 20 --episodes 500
    python -m src.scripts.bayes_tune --trials 20 --episodes 500 --out configs/best_params.yaml
"""

from __future__ import annotations

import argparse
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.envs.drone_continuous_env import DroneContinuousEnv, WorldConfig
from src.agents.dqn_agent import DQNAgent


# ── objective function ────────────────────────────────────────────────────────

def objective(trial, n_episodes: int = 500) -> float:
    """Run one DQN trial with sampled hyperparameters; return rolling success rate."""

    # ── sample hyperparameters ────────────────────────────────────────────────
    lr           = trial.suggest_float("lr",           1e-4,  1e-2, log=True)
    batch_size   = trial.suggest_categorical("batch_size", [64, 128, 256, 512])
    eps_decay    = trial.suggest_float("eps_decay",    0.9990, 0.9999)
    tau          = trial.suggest_float("tau",          0.001,  0.02)
    gamma        = trial.suggest_float("gamma",        0.97,   0.999)

    # ── build env & agent ─────────────────────────────────────────────────────
    env = DroneContinuousEnv(
        world_config=WorldConfig(),
        max_steps=800,
        goal_radius=10.0,
        seed=trial.number,
    )

    agent = DQNAgent(
        obs_dim         = DroneContinuousEnv.OBS_DIM,
        n_actions       = DroneContinuousEnv.NUM_ACTIONS,
        hidden          = [256, 256],
        lr              = lr,
        gamma           = gamma,
        tau             = tau,
        eps_start       = 1.0,
        eps_end         = 0.05,
        eps_decay       = eps_decay,
        buffer_capacity = 50_000,
        batch_size      = batch_size,
        learning_starts = 500,
    )

    # ── heuristic warm-start for first 100 episodes ───────────────────────────
    from collections import deque
    success_buf = deque(maxlen=100)

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()

        while True:
            # warm-start first 100 episodes with heuristic
            if ep <= 100:
                rel_gx, rel_gy = float(obs[14]), float(obs[15])
                if abs(rel_gx) >= abs(rel_gy):
                    action = 3 if rel_gx > 0 else 2
                else:
                    action = 0 if rel_gy > 0 else 1
                if random.random() < 0.3:
                    action = env.action_space.sample()
            else:
                action = agent.act(obs)

            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.push(obs, action, reward, next_obs, float(terminated or truncated))
            agent.learn()
            obs = next_obs

            if terminated or truncated:
                if ep > 100:
                    agent.decay_epsilon()
                success_buf.append(float(info.get("success", False)))
                break

        # pruning: Optuna can prune unpromising trials early
        if ep % 100 == 0 and ep >= 200:
            rolling = float(np.mean(success_buf))
            trial.report(rolling, ep)
            try:
                import optuna
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()
            except ImportError:
                pass

    env.close()
    return float(np.mean(success_buf))


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    try:
        import optuna
    except ImportError:
        print("Optuna not installed. Run: pip install optuna")
        sys.exit(1)

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials",   type=int, default=20,
                    help="Number of Optuna trials (default 20)")
    ap.add_argument("--episodes", type=int, default=500,
                    help="Training episodes per trial (default 500)")
    ap.add_argument("--out",      default="configs/best_params.yaml",
                    help="Where to save best parameters")
    ap.add_argument("--seed",     type=int, default=42)
    args = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner  = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=200)

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name="dqn_drone_v3",
    )

    print(f"\nBayesian hyperparameter tuning — {args.trials} trials × {args.episodes} episodes")
    print("Optimising: learning_rate, batch_size, epsilon_decay, tau, gamma\n")

    study.optimize(
        lambda trial: objective(trial, n_episodes=args.episodes),
        n_trials=args.trials,
        show_progress_bar=True,
    )

    best = study.best_trial
    print(f"\n{'='*55}")
    print(f"  Best trial  : #{best.number}")
    print(f"  Best value  : {best.value:.4f} (rolling success rate)")
    print(f"  Parameters  :")
    for k, v in best.params.items():
        print(f"    {k:20s}: {v}")
    print(f"{'='*55}\n")

    # ── save best params to YAML ──────────────────────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    best_cfg = {
        "training": {
            "lr":    best.params["lr"],
            "gamma": best.params["gamma"],
        },
        "replay": {
            "batch_size": best.params["batch_size"],
        },
        "exploration": {
            "eps_decay": best.params["eps_decay"],
        },
        "training_tau": {
            "tau": best.params["tau"],
        },
        "bayes_tune_result": {
            "best_rolling_success": round(best.value, 4),
            "n_trials":             args.trials,
            "n_episodes_per_trial": args.episodes,
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(best_cfg, f, default_flow_style=False)

    print(f"Best parameters saved to: {out_path}")
    print("Use these values in dqn_config_v3.yaml for the final training run.")


if __name__ == "__main__":
    main()
