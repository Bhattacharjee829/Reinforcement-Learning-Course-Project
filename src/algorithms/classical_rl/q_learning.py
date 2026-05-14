"""q_learning.py — off-policy tabular Q-learning for DroneAbstractMDP."""

import numpy as np
from collections import defaultdict


def q_learning(mdp, n_episodes=1000, alpha=0.1, gamma=0.99,
               eps_start=1.0, eps_end=0.05, eps_decay=0.995,
               max_steps=300):
    Q   = defaultdict(lambda: defaultdict(float))
    eps = eps_start
    history = []   # (episode, return)

    for ep in range(n_episodes):
        s      = mdp.start
        ep_ret = 0.0
        for _ in range(max_steps):
            # ε-greedy
            if np.random.rand() < eps:
                a = np.random.randint(mdp.N_ACTIONS)
            else:
                a = max(range(mdp.N_ACTIONS), key=lambda x: Q[s][x])

            # sample next state from T
            trans = mdp.transitions(s, a)
            probs, nexts = zip(*trans)
            s2 = nexts[np.random.choice(len(nexts), p=probs)]
            r  = mdp.reward(s, a)

            # off-policy update
            best_q2 = max(Q[s2][x] for x in range(mdp.N_ACTIONS))
            Q[s][a] += alpha * (r + gamma * best_q2 * (1 - mdp.is_terminal(s2)) - Q[s][a])

            ep_ret += r
            s = s2
            if mdp.is_terminal(s):
                break

        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [Q-learning] ep {ep+1:4d} | return {ep_ret:7.1f} | ε={eps:.3f}")

    return dict(Q), history
