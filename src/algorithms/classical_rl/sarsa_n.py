"""
sarsa_n.py — SARSA(n) forward and backward view.
Operates on DroneAbstractMDP. Updates Q directly (no model needed for policy).

Forward view  : n-step on-policy Q updates using explicit n-step return buffer.
                G_t^(n) = r_{t+1} + γr_{t+2} + ... + γ^{n-1}r_{t+n} + γ^n Q(s_{t+n}, a_{t+n})

Backward view : eligibility traces on Q, pruned after ~n steps (n-cutoff).
                lam = 1 - 1/n approximates n-step credit assignment.
"""

import numpy as np
from collections import defaultdict


def _eps_greedy(Q, s, n_actions, eps):
    if np.random.rand() < eps:
        return np.random.randint(n_actions)
    return max(range(n_actions), key=lambda a: Q[s][a])


def _step(mdp, s, a):
    trans = mdp.transitions(s, a)
    probs, nexts = zip(*trans)
    s2 = nexts[np.random.choice(len(nexts), p=probs)]
    return s2, mdp.reward(s, a)


# ---------------------------------------------------------------
# SARSA(n) FORWARD VIEW
# ---------------------------------------------------------------

def sarsa_n_forward(mdp, n=3, alpha=0.1, gamma=0.99,
                    eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                    n_episodes=1000, max_steps=300):
    Q, eps, history = defaultdict(lambda: defaultdict(float)), eps_start, []

    for ep in range(n_episodes):
        s      = mdp.start
        a      = _eps_greedy(Q, s, mdp.N_ACTIONS, eps)
        buf    = []          # rolling (s, a, r) buffer, length ≤ n
        ep_ret = 0.0

        for _ in range(max_steps):
            s2, r   = _step(mdp, s, a)
            a2      = _eps_greedy(Q, s2, mdp.N_ACTIONS, eps)
            buf.append((s, a, r))
            ep_ret += r

            if len(buf) == n:
                s0, a0 = buf[0][0], buf[0][1]
                G = sum(gamma**i * buf[i][2] for i in range(n))
                G += gamma**n * Q[s2][a2] * (not mdp.is_terminal(s2))
                Q[s0][a0] += alpha * (G - Q[s0][a0])
                buf.pop(0)

            s, a = s2, a2
            if mdp.is_terminal(s):
                # flush without bootstrap (terminal)
                for i in range(len(buf)):
                    G = sum(gamma**j * buf[i+j][2] for j in range(len(buf) - i))
                    Q[buf[i][0]][buf[i][1]] += alpha * (G - Q[buf[i][0]][buf[i][1]])
                break

        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [SARSA({n}) fwd] ep {ep+1:4d} | ret {ep_ret:7.1f} | ε={eps:.3f}")

    return dict(Q), history


# ---------------------------------------------------------------
# SARSA(n) BACKWARD VIEW  (eligibility traces with n-step cutoff)
# ---------------------------------------------------------------

def sarsa_n_backward(mdp, n=3, alpha=0.1, gamma=0.99,
                     eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                     n_episodes=1000, max_steps=300):
    lam  = 1.0 - 1.0 / max(n, 1)    # trace decay matched to n-step horizon
    Q, eps, history = defaultdict(lambda: defaultdict(float)), eps_start, []

    for ep in range(n_episodes):
        s      = mdp.start
        a      = _eps_greedy(Q, s, mdp.N_ACTIONS, eps)
        E      = defaultdict(lambda: defaultdict(float))
        ep_ret = 0.0

        for _ in range(max_steps):
            s2, r   = _step(mdp, s, a)
            a2      = _eps_greedy(Q, s2, mdp.N_ACTIONS, eps)
            delta   = r + gamma * Q[s2][a2] * (not mdp.is_terminal(s2)) - Q[s][a]
            E[s][a] = 1.0              # replacing trace
            for ss in list(E):
                for aa in list(E[ss]):
                    Q[ss][aa]  += alpha * delta * E[ss][aa]
                    E[ss][aa]  *= gamma * lam
                    if E[ss][aa] < 1e-8:    # n-cutoff: prune negligible traces
                        del E[ss][aa]
            ep_ret += r
            s, a = s2, a2
            if mdp.is_terminal(s): break

        eps = max(eps_end, eps * eps_decay)
        history.append((ep, ep_ret))
        if (ep+1) % 200 == 0:
            print(f"  [SARSA({n}) bwd] ep {ep+1:4d} | ret {ep_ret:7.1f} | ε={eps:.3f}")

    return dict(Q), history
