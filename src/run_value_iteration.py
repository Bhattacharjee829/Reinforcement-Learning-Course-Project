"""run_value_iteration.py — run VI on abstract MDP, save value heatmap and policy."""

import os, json
from src.envs.drone_abstract_mdp import DroneAbstractMDP
from src.envs.world_config import WorldConfig
from src.algorithms.dynamic_programming.value_iteration import value_iteration


def main():
    print("=" * 55)
    print("  Value Iteration on Abstract MDP")
    print("=" * 55)

    world = WorldConfig()
    mdp   = DroneAbstractMDP(world=world, rows=20, cols=20)
    V, policy = value_iteration(mdp, gamma=0.99)

    action_names = {0:"UP", 1:"DOWN", 2:"LEFT", 3:"RIGHT", 4:"HOVER"}
    print(f"\nV(start) = {V[mdp.start]:.3f}")
    print("\nSample policy (10 states):")
    for s in list(policy.keys())[:10]:
        print(f"  {s} → {action_names[policy[s]]}")

    # --- save policy kernel and value function to disk ---
    os.makedirs("results", exist_ok=True)
    with open("results/vi_policy.json", "w") as f:
        json.dump({str(k): v for k, v in policy.items()}, f, indent=2)
    with open("results/vi_values.json", "w") as f:
        json.dump({str(k): v for k, v in V.items()}, f, indent=2)
    print("\n  Policy saved  → results/vi_policy.json")
    print("  Values saved  → results/vi_values.json")

    # --- optional heatmap ---
    try:
        import numpy as np, matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        b_top = mdp.n_batt - 1
        grid  = np.full((mdp.rows, mdp.cols), float("nan"))
        for (r, c, b), val in V.items():
            if b == b_top:
                grid[r, c] = val

        os.makedirs("results/figures", exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(grid, origin="lower", cmap="RdYlGn")
        plt.colorbar(im, ax=ax, label="V(s)")
        ax.set_title(f"Value Function — VI ({mdp.rows}×{mdp.cols} grid)")
        ax.set_xlabel("col"); ax.set_ylabel("row")
        fig.savefig("results/figures/value_heatmap.png", dpi=120)
        plt.close(fig)
        print("  Heatmap saved → results/figures/value_heatmap.png")
    except ImportError:
        print("  (matplotlib not found — skipping heatmap)")


if __name__ == "__main__":
    main()
