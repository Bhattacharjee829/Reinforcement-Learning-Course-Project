"""
evaluate_dqn.py
---------------
Load a trained V3 DQN checkpoint and evaluate over N episodes
with no exploration (deterministic greedy policy).

All environment parameters are set via attribute override after
construction so this works regardless of constructor signature version.

Usage
-----
  python -m src.training.evaluate_dqn --model checkpoints/dqn_v3/best.pt
  python -m src.training.evaluate_dqn --model checkpoints/dqn_v3/best.pt --episodes 200
  python -m src.training.evaluate_dqn --model checkpoints/dqn_v3/best.pt --no_wrapper
"""

import argparse
import json
import os

import numpy as np

from src.envs.drone_continuous_env import DroneContinuousEnv
from src.envs.curriculum_wrapper   import CurriculumWrapper
from src.envs.world_config         import WorldConfig
from src.agents.dqn_agent          import DQNAgent


def make_env(max_steps: int, goal_radius: float,
             battery_drain: float, use_wrapper: bool):
    """
    Build the evaluation environment.
    All non-default parameters are injected via attribute assignment
    so we never rely on a specific constructor signature.
    """
    world    = WorldConfig()
    base_env = DroneContinuousEnv(world=world)

    # override attributes directly — works with any version of the env
    base_env.max_steps   = max_steps
    base_env.goal_radius = goal_radius

    # battery drain attribute may be named 'drain' or 'battery_drain'
    if hasattr(base_env, "drain"):
        base_env.drain        = battery_drain
    if hasattr(base_env, "battery_drain"):
        base_env.battery_drain = battery_drain

    if not use_wrapper:
        return base_env, "raw env, no wrapper"

    # build wrapper with no arguments beyond the env itself
    wrapper = CurriculumWrapper(base_env)

    # disable all extra shaping so we measure pure policy performance
    wrapper.progress_scale    = 0.0
    wrapper.step_penalty      = 0.0
    wrapper.collision_penalty = 0.0
    wrapper.verbose           = False

    # jump to final difficulty stage
    wrapper.stage = 4
    try:
        wrapper._apply_stage(4)
    except Exception:
        pass   # safe to skip if stage management fails

    return wrapper, "CurriculumWrapper stage=4, no shaping"


def evaluate(model_path: str,
             n_episodes: int    = 100,
             seed: int          = 0,
             max_steps: int     = 800,
             goal_radius: float = 10.0,
             use_wrapper: bool  = True,
             battery_drain: float = 0.001) -> dict:

    env, mode_label = make_env(max_steps, goal_radius, battery_drain, use_wrapper)

    obs_dim   = DroneContinuousEnv.OBS_DIM
    n_actions = env.action_space.n

    agent = DQNAgent(obs_dim=obs_dim, n_actions=n_actions)
    agent.load(model_path)
    agent.eps = 0.0   # pure greedy — no exploration

    all_returns    = []
    all_successes  = []
    all_collisions = []
    all_timeouts   = []
    all_lengths    = []
    all_pq         = []
    all_energy     = []

    print(f"\n  Evaluating {n_episodes} episodes")
    print(f"  Mode         : {mode_label}")
    print(f"  goal_radius  : {goal_radius}    max_steps : {max_steps}")
    print(f"  battery_drain: {battery_drain}  "
          f"(depletes at ~{int(1.0 / battery_drain)} steps)\n")

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)

        ep_return  = 0.0
        pq_sum     = 0.0
        step_count = 0
        success    = False
        collision  = False

        while True:
            action = agent.act(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            ep_return  += reward
            pq_sum     += float(info.get("pq", 0.5))
            step_count += 1

            if info.get("success",   False): success   = True
            if info.get("collision", False): collision = True

            if terminated or truncated or step_count >= max_steps:
                break

        timeout      = (not success) and (not collision)
        battery_left = float(info.get("battery", 0.0))

        all_returns.append(ep_return)
        all_successes.append(int(success))
        all_collisions.append(int(collision))
        all_timeouts.append(int(timeout))
        all_lengths.append(step_count)
        all_pq.append(pq_sum / max(step_count, 1))
        all_energy.append(1.0 - battery_left)

    env.close()

    results = {
        "model":               model_path,
        "n_episodes":          n_episodes,
        "eval_mode":           mode_label,
        "goal_radius":         goal_radius,
        "max_steps":           max_steps,
        "battery_drain":       battery_drain,
        "success_rate":        float(np.mean(all_successes)),
        "collision_rate":      float(np.mean(all_collisions)),
        "timeout_rate":        float(np.mean(all_timeouts)),
        "avg_return":          float(np.mean(all_returns)),
        "std_return":          float(np.std(all_returns)),
        "avg_path_length":     float(np.mean(all_lengths)),
        "avg_perception_qual": float(np.mean(all_pq)),
        "avg_energy_used":     float(np.mean(all_energy)),
    }

    print(f"  {'─'*48}")
    print(f"  {'Metric':<30} {'Value':>12}")
    print(f"  {'─'*48}")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:<30} {v:>12.4f}")
        else:
            print(f"  {k:<30} {str(v):>12}")
    print(f"  {'─'*48}\n")

    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate a trained V3 DQN checkpoint")
    ap.add_argument("--model",         required=True,
                    help="path to .pt checkpoint")
    ap.add_argument("--episodes",      type=int,   default=100)
    ap.add_argument("--max_steps",     type=int,   default=800)
    ap.add_argument("--goal_radius",   type=float, default=10.0)
    ap.add_argument("--battery_drain", type=float, default=0.001)
    ap.add_argument("--seed",          type=int,   default=0)
    ap.add_argument("--no_wrapper",    action="store_true",
                    help="evaluate on raw env without CurriculumWrapper")
    ap.add_argument("--out",           default="results/dqn_v3/eval_results.json")
    args = ap.parse_args()

    results = evaluate(
        model_path    = args.model,
        n_episodes    = args.episodes,
        seed          = args.seed,
        max_steps     = args.max_steps,
        goal_radius   = args.goal_radius,
        battery_drain = args.battery_drain,
        use_wrapper   = not args.no_wrapper,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {args.out}")