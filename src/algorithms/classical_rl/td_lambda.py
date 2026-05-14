"""
td_lambda.py — TD(λ) forward and backward view.
Operates on DroneAbstractMDP (finite states, known transitions).
Updates state value function V; policy extracted via model lookahead.

Forward view  : offline, λ-weighted sum of all n-step returns (requires full episode).
                G_t^λ = (1-λ) Σ_{n=1}^{T-t-1} λ^{n-1} G_t^(n)  +  λ^{T-t-1} G_t^{T-t}
                Mathematically clean; computationally expensive.

Backward view : online eligibility traces; equivalent to forward view.
                Practical implementation. λ=0 → TD(0), λ→1 → Monte Carlo.
"""

import numpy as np
from collections import defaultdict


def _eps_action(V, mdp, s, eps, gamma):
    if np.random.rand() < eps:
        return np.random.randint(mdp.N_ACTIONS)
    qs = [mdp.reward(s, a) + gamma * sum(p * V[s2] for p, s2 in mdp.transitions(s, a))
          for a in range(mdp.N_ACTIONS)]
    return int(np.argmax(qs))


def _step(mdp, s, a):
    trans = mdp.transitions(s, a)
    probs, nexts = zip(*trans)
    s2 = nexts[np.random.choice(len(nexts), p=probs)]
    return s2, mdp.reward(s, a)


def _extract_policy(V, mdp, gamma):
    return {s: int(np.argmax(
                [mdp.reward(s, a) + gamma * sum(p * V[s2] for p, s2 in mdp.transitions(s, a))
                 for a in range(mdp.N_ACTIONS)]))
            for s in mdp.states() if not mdp.is_terminal(s)}


# ---------------------------------------------------------------
# TD(λ) FORWARD VIEW  (offline — updates after full episode)
# ---------------------------------------------------------------

def td_lambda_forward(mdp, lam=0.9, alpha=0.1, gamma=0.99,
                      eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                      n_episodes=1000, max_steps=300):
    V, eps, history = defaultdict(float), eps_start, []

    for ep in range(n_episodes):
        # --- generate full episode ---
        traj, s = [], mdp.start
        for _ in range(max_steps):
            a       = _eps_action(V, mdp, s, eps, gamma)
            s2, r   = _step(mdp, s, a)
            traj.append((s, r, s2))
            s = s2
            if mdp.is_terminal(s): break

        T = len(traj)

        # --- compute λ-return for each timestep and update V ---
        for t in range(T):
            G_lam = 0.0
            for n in range(1, T - t + 1):
                # n-step return from t
                G_n = sum(gamma**i * traj[t+i][1] for i in range(n))
                if t + n < T:                       # not at terminal — bootstrap
                    G_n += gamma**n * V[traj[t+n][0]]
                # weight: (1-λ)λ^{n-1} for intermediate; λ^{T-t-1} for last
                w    = (1 - lam) * lam**(n-1) if n < T - t else lam**(T - t - 1)
                G_lam += w * G_n

            V[traj[t][0]] += alpha * (G_lam - V[traj[t][0]])

        ep_ret = sum(r for _, r, _ in traj)
        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [TD(λ={lam}) fwd] ep {ep+1:4d} | ret {ep_ret:7.1f} | ε={eps:.3f}")

    return V, _extract_policy(V, mdp, gamma), history


# ---------------------------------------------------------------
# TD(λ) BACKWARD VIEW  (online — updates every step)
# ---------------------------------------------------------------

def td_lambda_backward(mdp, lam=0.9, alpha=0.1, gamma=0.99,
                       eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                       n_episodes=1000, max_steps=300):
    V, eps, history = defaultdict(float), eps_start, []

    for ep in range(n_episodes):
        s, E, ep_ret = mdp.start, defaultdict(float), 0.0

        for _ in range(max_steps):
            a       = _eps_action(V, mdp, s, eps, gamma)
            s2, r   = _step(mdp, s, a)
            delta   = r + gamma * V[s2] * (not mdp.is_terminal(s2)) - V[s]
            E[s]    = 1.0              # replacing eligibility trace
            for ss in list(E):
                V[ss]  += alpha * delta * E[ss]
                E[ss]  *= gamma * lam
            ep_ret += r
            s = s2
            if mdp.is_terminal(s): break

        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [TD(λ={lam}) bwd] ep {ep+1:4d} | ret {ep_ret:7.1f} | ε={eps:.3f}")

    return V, _extract_policy(V, mdp, gamma), history
