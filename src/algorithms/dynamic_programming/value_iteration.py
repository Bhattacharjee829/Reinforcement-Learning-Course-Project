"""value_iteration.py — tabular Value Iteration for DroneAbstractMDP."""

import numpy as np


def value_iteration(mdp, gamma=0.99, theta=1e-6):
    V = {s: 0.0 for s in mdp.states()}
    it = 0
    while True:
        delta = 0.0
        for s in mdp.states():
            if mdp.is_terminal(s):
                continue
            v_new = max(
                mdp.reward(s, a) + gamma * sum(p * V[s2] for p, s2 in mdp.transitions(s, a))
                for a in range(mdp.N_ACTIONS)
            )
            delta = max(delta, abs(v_new - V[s]))
            V[s]  = v_new
        it += 1
        if it % 50 == 0:
            print(f"  VI sweep {it:4d} | delta={delta:.6f}")
        if delta < theta:
            break
    print(f"  Converged in {it} sweeps. V(start)={V[mdp.start]:.2f}")
    policy = extract_policy(mdp, V, gamma)
    return V, policy


def extract_policy(mdp, V, gamma=0.99):
    policy = {}
    for s in mdp.states():
        if mdp.is_terminal(s):
            policy[s] = 4
            continue
        qs = [mdp.reward(s, a) + gamma * sum(p * V[s2] for p, s2 in mdp.transitions(s, a))
              for a in range(mdp.N_ACTIONS)]
        policy[s] = int(np.argmax(qs))
    return policy
