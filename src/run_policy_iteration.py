"""run_policy_iteration.py — run PI on abstract MDP, print results."""

from src.envs.drone_abstract_mdp import DroneAbstractMDP
from src.envs.world_config import WorldConfig
from src.algorithms.dynamic_programming.policy_iteration import policy_iteration, q_values_from_V


def main():
    print("=" * 55)
    print("  Policy Iteration on Abstract MDP")
    print("=" * 55)

    world  = WorldConfig()
    mdp    = DroneAbstractMDP(world=world, rows=20, cols=20)
    policy, V = policy_iteration(mdp, gamma=0.99)

    Q = q_values_from_V(mdp, V)
    action_names = {0:"UP", 1:"DOWN", 2:"LEFT", 3:"RIGHT", 4:"HOVER"}

    print(f"\nV(start) = {V[mdp.start]:.3f}")
    print(f"\nSample policy (10 states):")
    for s in list(policy.keys())[:10]:
        print(f"  {s} → {action_names[policy[s]]}")


if __name__ == "__main__":
    main()
