"""run_env_demo.py — sanity check: random agent steps through environment."""

from src.envs.drone_continuous_env import DroneContinuousEnv
from src.envs.world_config import WorldConfig
import numpy as np


def main():
    print("=" * 55)
    print("  Drone Environment Demo — Random Agent")
    print("=" * 55)

    world = WorldConfig()
    env   = DroneContinuousEnv(world=world, max_steps=200)

    obs, _ = env.reset(seed=0)
    print(f"Obs shape : {obs.shape}   (expected: ({DroneContinuousEnv.OBS_DIM},))")
    print(f"Obs space : {env.observation_space}")
    print(f"Act space : {env.action_space}")

    total_r = 0.0
    for step in range(200):
        a = env.action_space.sample()
        obs, r, done, trunc, info = env.step(a)
        total_r += r
        if step % 30 == 0:
            print(f"  step {step:3d} | a={a} | r={r:6.2f} | zone={info['zone']:9s} | "
                  f"batt={info['battery']:.3f} | collision={info['collision']}")
        if done or trunc:
            print(f"  Ended at step {step} | collision={info['collision']}")
            break

    print(f"\n  Total reward : {total_r:.2f}")

    # --- Abstract MDP demo ---
    print("\n" + "=" * 55)
    print("  Abstract MDP Demo")
    print("=" * 55)
    from src.envs.drone_abstract_mdp import DroneAbstractMDP
    mdp = DroneAbstractMDP(world=world, rows=20, cols=20)
    mdp.print_grid()
    print(f"\nTotal states : {len(mdp.states())}")
    print(f"Start state  : {mdp.start}")
    print(f"Goal cell    : {mdp.goal_rc}")
    s = mdp.start
    print(f"\nT(start, RIGHT) sample:")
    for prob, ns in mdp.transitions(s, 3)[:4]:
        print(f"  p={prob:.3f} → {ns}")
    print(f"R(start, RIGHT) = {mdp.reward(s, 3):.2f}")


if __name__ == "__main__":
    main()
