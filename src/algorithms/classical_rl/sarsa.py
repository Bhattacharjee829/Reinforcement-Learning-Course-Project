"""
sarsa.py — SARSA(λ) forward and backward view.
Operates on DroneAbstractMDP. Updates Q directly.

Backward view : online eligibility traces (existing, efficient).
Forward view  : offline λ-weighted n-step returns (theoretical reference).
                Mathematically equivalent to backward view; requires full episode.
"""

import numpy as np
from collections import defaultdict


def _eps_greedy(Q, s, n_actions, eps):
    if np.random.rand() < eps:
        return np.random.randint(n_actions)
    return max(range(n_actions), key=lambda a: Q[s][a])


def _sample_next(mdp, s, a):
    trans = mdp.transitions(s, a)
    probs, nexts = zip(*trans)
    s2 = nexts[np.random.choice(len(nexts), p=probs)]
    return s2, mdp.reward(s, a)


# ---------------------------------------------------------------
# SARSA(λ) BACKWARD VIEW  (online — updates every step)
# ---------------------------------------------------------------

def sarsa_lambda(mdp, n_episodes=1000, alpha=0.1, gamma=0.99, lam=0.9,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.995, max_steps=300):
    """SARSA(λ) backward view with replacing eligibility traces."""
    Q, eps, history = defaultdict(lambda: defaultdict(float)), eps_start, []

    for ep in range(n_episodes):
        s      = mdp.start
        a      = _eps_greedy(Q, s, mdp.N_ACTIONS, eps)
        E      = defaultdict(lambda: defaultdict(float))
        ep_ret = 0.0

        for _ in range(max_steps):
            s2, r = _sample_next(mdp, s, a)
            a2    = _eps_greedy(Q, s2, mdp.N_ACTIONS, eps)
            delta = r + gamma * Q[s2][a2] * (not mdp.is_terminal(s2)) - Q[s][a]
            E[s][a] = 1.0
            for ss in list(E):
                for aa in list(E[ss]):
                    Q[ss][aa]  += alpha * delta * E[ss][aa]
                    E[ss][aa]  *= gamma * lam
            ep_ret += r
            s, a = s2, a2
            if mdp.is_terminal(s): break

        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [SARSA(λ={lam}) bwd] ep {ep+1:4d} | ret {ep_ret:7.1f} | ε={eps:.3f}")

    return dict(Q), history


# ---------------------------------------------------------------
# SARSA(λ) FORWARD VIEW  (offline — updates after full episode)
# G_t^λ = (1-λ) Σ_{n=1}^{T-t-1} λ^{n-1} G_t^(n,Q)  +  λ^{T-t-1} G_t^{T-t}(Q)
# ---------------------------------------------------------------

def sarsa_lambda_forward(mdp, lam=0.9, alpha=0.1, gamma=0.99,
                         eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                         n_episodes=1000, max_steps=300):
    """
    SARSA(λ) forward view: offline computation of λ-weighted n-step SARSA returns.
    Mathematically equivalent to the backward view; more expensive per episode.
    Included for completeness and to demonstrate the forward/backward equivalence.
    """
    Q, eps, history = defaultdict(lambda: defaultdict(float)), eps_start, []

    for ep in range(n_episodes):
        # generate full episode trajectory: (s, a, r)
        traj, s = [], mdp.start
        a = _eps_greedy(Q, s, mdp.N_ACTIONS, eps)
        for _ in range(max_steps):
            s2, r = _sample_next(mdp, s, a)
            a2    = _eps_greedy(Q, s2, mdp.N_ACTIONS, eps)
            traj.append((s, a, r))
            s, a = s2, a2
            if mdp.is_terminal(s): break
        traj.append((s, a, 0.0))   # sentinel terminal entry
        T = len(traj) - 1

        # compute λ-return for each timestep t and update Q
        for t in range(T):
            G_lam = 0.0
            for n in range(1, T - t + 1):
                # n-step SARSA return from t
                G_n = sum(gamma**i * traj[t+i][2] for i in range(n))
                if t + n <= T:
                    sn, an = traj[t+n][0], traj[t+n][1]
                    G_n += gamma**n * Q[sn][an] * (not mdp.is_terminal(sn))
                w     = (1 - lam) * lam**(n-1) if n < T - t else lam**(T - t - 1)
                G_lam += w * G_n
            Q[traj[t][0]][traj[t][1]] += alpha * (G_lam - Q[traj[t][0]][traj[t][1]])

        ep_ret = sum(r for _, _, r in traj[:-1])
        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [SARSA(λ={lam}) fwd] ep {ep+1:4d} | ret {ep_ret:7.1f} | ε={eps:.3f}")

    return dict(Q), history
