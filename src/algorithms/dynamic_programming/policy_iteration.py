"""policy_iteration.py — tabular Policy Iteration for DroneAbstractMDP."""

import numpy as np


def policy_evaluation(mdp, policy, gamma=0.99, theta=1e-6):
    V = {s: 0.0 for s in mdp.states()}
    while True:
        delta = 0.0
        for s in mdp.states():
            if mdp.is_terminal(s):
                continue
            a   = policy[s]
            v   = mdp.reward(s, a) + gamma * sum(p * V[s2] for p, s2 in mdp.transitions(s, a))
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < theta:
            break
    return V


def policy_improvement(mdp, V, old_policy, gamma=0.99):   # ← FIXED: added old_policy
    policy = {}
    stable = True
    for s in mdp.states():
        if mdp.is_terminal(s):
            policy[s] = 4
            continue
        old = old_policy.get(s, 4)                         # ← FIXED: reads from old_policy
        qs  = [mdp.reward(s,a) + gamma*sum(p*V[s2] for p,s2 in mdp.transitions(s,a))
               for a in range(mdp.N_ACTIONS)]
        policy[s] = int(np.argmax(qs))
        if policy[s] != old:
            stable = False
    return policy, stable


def policy_iteration(mdp, gamma=0.99):
    policy = {s: 4 for s in mdp.states()}   # init: all HOVER
    it     = 0
    while True:
        V            = policy_evaluation(mdp, policy, gamma)
        policy, done = policy_improvement(mdp, V, policy, gamma)  # ← FIXED: pass policy
        it += 1
        print(f"  PI iteration {it:3d} | stable={done}")
        if done:
            break
    print(f"  Converged in {it} iterations. V(start)={V[mdp.start]:.2f}")
    return policy, V


def q_values_from_V(mdp, V, gamma=0.99):
    """Return Q[s][a] dict from value function V."""
    return {s: {a: mdp.reward(s,a) + gamma*sum(p*V[s2] for p,s2 in mdp.transitions(s,a))
                for a in range(mdp.N_ACTIONS)}
            for s in mdp.states()}