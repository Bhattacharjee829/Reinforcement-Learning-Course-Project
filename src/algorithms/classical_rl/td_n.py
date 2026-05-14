"""
td_n.py — TD(n) forward and backward view.
Operates on DroneAbstractMDP (finite states, known transitions).
Updates state value function V; policy extracted via model lookahead.

Forward view  : explicitly compute n-step return G_t^(n) before each update.
Backward view : eligibility traces on V, pruned after ~n steps (n-cutoff).
"""

import numpy as np
from collections import defaultdict


def _greedy_v(V, mdp, s, gamma):
    """Extract greedy action from V using one-step model lookahead."""
    qs = [mdp.reward(s, a) + gamma * sum(p * V[s2] for p, s2 in mdp.transitions(s, a))
          for a in range(mdp.N_ACTIONS)]
    return int(np.argmax(qs))


def _eps_action(V, mdp, s, eps, gamma):
    if np.random.rand() < eps:
        return np.random.randint(mdp.N_ACTIONS)
    return _greedy_v(V, mdp, s, gamma)


def _step(mdp, s, a):
    trans = mdp.transitions(s, a)
    probs, nexts = zip(*trans)
    s2 = nexts[np.random.choice(len(nexts), p=probs)]
    return s2, mdp.reward(s, a)


def _extract_policy(V, mdp, gamma):
    return {s: _greedy_v(V, mdp, s, gamma)
            for s in mdp.states() if not mdp.is_terminal(s)}


# ---------------------------------------------------------------
# TD(n) FORWARD VIEW
# G_t^(n) = r_{t+1} + γr_{t+2} + ... + γ^{n-1}r_{t+n} + γ^n V(s_{t+n})
# ---------------------------------------------------------------

def td_n_forward(mdp, n=3, alpha=0.1, gamma=0.99,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                 n_episodes=1000, max_steps=300):
    V, eps, history = defaultdict(float), eps_start, []

    for ep in range(n_episodes):
        s      = mdp.start
        buf    = []          # rolling (state, reward) buffer, length ≤ n
        ep_ret = 0.0

        for _ in range(max_steps):
            a       = _eps_action(V, mdp, s, eps, gamma)
            s2, r   = _step(mdp, s, a)
            buf.append((s, r))
            ep_ret += r

            if len(buf) == n:                   # enough steps to update
                s0 = buf[0][0]
                G  = sum(gamma**i * buf[i][1] for i in range(n))
                G += gamma**n * V[s2] * (not mdp.is_terminal(s2))
                V[s0] += alpha * (G - V[s0])
                buf.pop(0)

            s = s2
            if mdp.is_terminal(s):
                # flush remaining buffer without bootstrap
                for i in range(len(buf)):
                    G = sum(gamma**j * buf[i+j][1] for j in range(len(buf) - i))
                    V[buf[i][0]] += alpha * (G - V[buf[i][0]])
                break

        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [TD({n}) fwd] ep {ep+1:4d} | ret {ep_ret:7.1f} | ε={eps:.3f}")

    return V, _extract_policy(V, mdp, gamma), history


# ---------------------------------------------------------------
# TD(n) BACKWARD VIEW
# Eligibility traces on V; traces pruned once they fall below 1e-8
# (equivalent to zeroing after ~n steps when lam = 1 - 1/n)
# ---------------------------------------------------------------

def td_n_backward(mdp, n=3, alpha=0.1, gamma=0.99,
                  eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                  n_episodes=1000, max_steps=300):
    lam  = 1.0 - 1.0 / max(n, 1)   # trace decay matched to n-step horizon
    V, eps, history = defaultdict(float), eps_start, []

    for ep in range(n_episodes):
        s, E, ep_ret = mdp.start, defaultdict(float), 0.0

        for _ in range(max_steps):
            a       = _eps_action(V, mdp, s, eps, gamma)
            s2, r   = _step(mdp, s, a)
            delta   = r + gamma * V[s2] * (not mdp.is_terminal(s2)) - V[s]
            E[s]    = 1.0                        # replacing trace
            for ss in list(E):
                V[ss]  += alpha * delta * E[ss]
                E[ss]  *= gamma * lam
                if E[ss] < 1e-8:                 # n-cutoff: prune negligible
                    del E[ss]
            ep_ret += r
            s = s2
            if mdp.is_terminal(s): break

        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [TD({n}) bwd] ep {ep+1:4d} | ret {ep_ret:7.1f} | ε={eps:.3f}")

    return V, _extract_policy(V, mdp, gamma), history
