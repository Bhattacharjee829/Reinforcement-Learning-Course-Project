"""monte_carlo.py — first-visit Monte Carlo control for DroneAbstractMDP."""

import numpy as np
from collections import defaultdict


def monte_carlo(mdp, n_episodes=1000, gamma=0.99,
                eps_start=1.0, eps_end=0.05, eps_decay=0.995, max_steps=300):
    """First-visit on-policy MC control with ε-greedy."""
    Q       = defaultdict(lambda: defaultdict(float))
    counts  = defaultdict(lambda: defaultdict(int))
    eps     = eps_start
    history = []

    for ep in range(n_episodes):
        # generate episode
        traj = []
        s = mdp.start
        for _ in range(max_steps):
            if np.random.rand() < eps:
                a = np.random.randint(mdp.N_ACTIONS)
            else:
                a = max(range(mdp.N_ACTIONS), key=lambda x: Q[s][x])

            trans = mdp.transitions(s, a)
            probs, nexts = zip(*trans)
            s2 = nexts[np.random.choice(len(nexts), p=probs)]
            r  = mdp.reward(s, a)
            traj.append((s, a, r))
            s  = s2
            if mdp.is_terminal(s):
                break

        # first-visit returns
        G, visited = 0.0, set()
        for s, a, r in reversed(traj):
            G = gamma * G + r
            if (s, a) not in visited:
                visited.add((s, a))
                counts[s][a] += 1
                Q[s][a] += (G - Q[s][a]) / counts[s][a]   # incremental mean

        ep_ret = sum(r for _, _, r in traj)
        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [MC] ep {ep+1:4d} | return {ep_ret:7.1f} | ε={eps:.3f}")

    return dict(Q), history
