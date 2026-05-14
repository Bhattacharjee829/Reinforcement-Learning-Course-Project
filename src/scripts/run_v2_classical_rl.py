"""
run_v2_classical_rl.py
----------------------
V2 submission entry-point — runs ALL classical RL algorithms on the
DroneAbstractMDP and saves results to results/classical_rl/.

Algorithms covered
------------------
  1. Monte Carlo (first-visit)
  2. Q-learning  (off-policy TD(0))
  3. SARSA       (on-policy  TD(0))
  4. SARSA(λ)    (backward view with eligibility traces)
  5. TD(n) forward  (n-step returns, on-policy)
  6. TD(n) backward (n-step returns with traces)
  7. SARSA-n forward  (n-step SARSA)
  8. SARSA-n backward (n-step SARSA with traces)

Usage
-----
  python -m src.scripts.run_v2_classical_rl
  python -m src.scripts.run_v2_classical_rl --episodes 10000 --n-step 5
  python -m src.scripts.run_v2_classical_rl --algo q_learning --episodes 8000
"""

import os
import json
import time
import argparse
import numpy as np
from src.envs.drone_abstract_mdp import DroneAbstractMDP


# ──────────────────────────────────────────────────────────────
# Helpers shared by all tabular algorithms
# ──────────────────────────────────────────────────────────────

def _epsilon_greedy(Q: dict, state, n_actions: int, epsilon: float) -> int:
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    q_vals = [Q[state].get(a, 0.0) for a in range(n_actions)]
    return int(np.argmax(q_vals))


def _step(mdp, state, action):
    if mdp.is_terminal(state):
        return state, 0.0, True

    transitions = mdp.get_transitions(state, action)

    if not transitions:
        return state, 0.0, True

    probs, nexts = zip(*[(p, s) for p, s in transitions])
    next_state = nexts[np.random.choice(len(nexts), p=list(probs))]
    reward = mdp.get_reward(state, action)
    done = mdp.is_terminal(next_state)

    return next_state, reward, done


def _decay_eps(epsilon, eps_end, eps_decay):
    return max(eps_end, epsilon * eps_decay)

def _reset_state(mdp):
    out = mdp.reset()

    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
        return out[0]

    return out
# ──────────────────────────────────────────────────────────────
# 1. Monte Carlo (first-visit)
# ──────────────────────────────────────────────────────────────

def monte_carlo(mdp, n_episodes=5000, alpha=0.1, gamma=0.99,
                eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
                max_steps=500):
    """
    First-visit Monte Carlo control.
    Waits until the end of each episode to update Q using actual returns.
    Higher variance than TD methods but unbiased.
    """
    from collections import defaultdict
    Q = defaultdict(lambda: defaultdict(float))
    returns = defaultdict(lambda: defaultdict(list))
    epsilon = eps_start
    history = []

    for ep in range(n_episodes):
        episode = []
        state = mdp.start_state
        for _ in range(max_steps):
            action = _epsilon_greedy(Q, state, mdp.N_ACTIONS, epsilon)
            next_state, reward, done = _step(mdp, state, action)
            episode.append((state, action, reward))
            state = next_state
            if done:
                break

        visited = set()
        G = 0.0
        for t in reversed(range(len(episode))):
            s, a, r = episode[t]
            G = gamma * G + r
            if (s, a) not in visited:
                visited.add((s, a))
                returns[s][a].append(G)
                Q[s][a] = float(np.mean(returns[s][a]))

        ep_ret = sum(r for _, _, r in episode)
        epsilon = _decay_eps(epsilon, eps_end, eps_decay)
        history.append(ep_ret)

        if (ep + 1) % 1000 == 0:
            avg = float(np.mean(history[-200:]))
            print(f"  [MC]         ep {ep+1:5d}/{n_episodes}  "
                  f"avg_ret(200)={avg:7.2f}  ε={epsilon:.4f}")

    return dict(Q), history


# ──────────────────────────────────────────────────────────────
# 2. Q-Learning (off-policy TD(0))
# ──────────────────────────────────────────────────────────────

def q_learning(mdp, n_episodes=5000, alpha=0.1, gamma=0.99,
               eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
               max_steps=500):
    """
    Q-Learning: off-policy TD(0) control.
    Update: Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]
    Off-policy because the target uses greedy max, not the actual next action.
    """
    from collections import defaultdict
    Q = defaultdict(lambda: defaultdict(float))
    epsilon = eps_start
    history = []

    for ep in range(n_episodes):
        state = mdp.start_state
        ep_ret = 0.0
        for _ in range(max_steps):
            action = _epsilon_greedy(Q, state, mdp.N_ACTIONS, epsilon)
            next_state, reward, done = _step(mdp, state, action)
            max_next = max(Q[next_state].get(a, 0.0) for a in range(mdp.N_ACTIONS))
            Q[state][action] += alpha * (
                reward + gamma * max_next * (1 - int(done)) - Q[state][action]
            )
            ep_ret += reward
            state = next_state
            if done:
                break

        epsilon = _decay_eps(epsilon, eps_end, eps_decay)
        history.append(ep_ret)

        if (ep + 1) % 1000 == 0:
            avg = float(np.mean(history[-200:]))
            print(f"  [Q-learning] ep {ep+1:5d}/{n_episodes}  "
                  f"avg_ret(200)={avg:7.2f}  ε={epsilon:.4f}")

    return dict(Q), history


# ──────────────────────────────────────────────────────────────
# 3. SARSA (on-policy TD(0))
# ──────────────────────────────────────────────────────────────

def sarsa(mdp, n_episodes=5000, alpha=0.1, gamma=0.99,
          eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
          max_steps=500):
    """
    SARSA: on-policy TD(0) control.
    Update: Q(s,a) ← Q(s,a) + α[r + γ Q(s',a') - Q(s,a)]
    On-policy because a' is the action actually chosen by the ε-greedy policy.
    More conservative than Q-learning near dangerous states.
    """
    from collections import defaultdict
    Q = defaultdict(lambda: defaultdict(float))
    epsilon = eps_start
    history = []

    for ep in range(n_episodes):
        state = mdp.start_state
        action = _epsilon_greedy(Q, state, mdp.N_ACTIONS, epsilon)
        ep_ret = 0.0

        for _ in range(max_steps):
            next_state, reward, done = _step(mdp, state, action)
            next_action = _epsilon_greedy(Q, next_state, mdp.N_ACTIONS, epsilon)
            Q[state][action] += alpha * (
                reward + gamma * Q[next_state].get(next_action, 0.0) * (1 - int(done))
                - Q[state][action]
            )
            ep_ret += reward
            state, action = next_state, next_action
            if done:
                break

        epsilon = _decay_eps(epsilon, eps_end, eps_decay)
        history.append(ep_ret)

        if (ep + 1) % 1000 == 0:
            avg = float(np.mean(history[-200:]))
            print(f"  [SARSA]      ep {ep+1:5d}/{n_episodes}  "
                  f"avg_ret(200)={avg:7.2f}  ε={epsilon:.4f}")

    return dict(Q), history


# ──────────────────────────────────────────────────────────────
# 4. SARSA(λ) — backward view with eligibility traces
# ──────────────────────────────────────────────────────────────

def sarsa_lambda(mdp, n_episodes=5000, alpha=0.1, gamma=0.99, lam=0.9,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
                 max_steps=500, replacing_traces=True):
    """
    SARSA(λ) with eligibility traces (backward view).
    λ=0 → pure TD(0)  |  λ=1 → Monte Carlo (in the limit)
    Eligibility traces propagate the TD error back through recently-visited
    (s,a) pairs, accelerating credit assignment.
    """
    from collections import defaultdict
    Q = defaultdict(lambda: defaultdict(float))
    epsilon = eps_start
    history = []

    for ep in range(n_episodes):
        state = mdp.start_state
        action = _epsilon_greedy(Q, state, mdp.N_ACTIONS, epsilon)
        E = defaultdict(lambda: defaultdict(float))
        ep_ret = 0.0

        for _ in range(max_steps):
            next_state, reward, done = _step(mdp, state, action)
            next_action = _epsilon_greedy(Q, next_state, mdp.N_ACTIONS, epsilon)

            delta = (reward
                     + gamma * Q[next_state].get(next_action, 0.0) * (1 - int(done))
                     - Q[state].get(action, 0.0))

            if replacing_traces:
                E[state][action] = 1.0
            else:
                E[state][action] = E[state].get(action, 0.0) + 1.0

            for s in list(E.keys()):
                for a in list(E[s].keys()):
                    Q[s][a] += alpha * delta * E[s][a]
                    E[s][a] *= gamma * lam
                    if E[s][a] < 1e-6:
                        del E[s][a]
                if not E[s]:
                    del E[s]

            ep_ret += reward
            state, action = next_state, next_action
            if done:
                break

        epsilon = _decay_eps(epsilon, eps_end, eps_decay)
        history.append(ep_ret)

        if (ep + 1) % 1000 == 0:
            avg = float(np.mean(history[-200:]))
            print(f"  [SARSA(λ)]   ep {ep+1:5d}/{n_episodes}  "
                  f"avg_ret(200)={avg:7.2f}  ε={epsilon:.4f}  λ={lam}")

    return dict(Q), history


# ──────────────────────────────────────────────────────────────
# 5. n-step TD (forward view, prediction)
# ──────────────────────────────────────────────────────────────

def td_n_forward(mdp, n=5, n_episodes=5000, alpha=0.1, gamma=0.99,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
                 max_steps=500):
    from collections import defaultdict
    V = defaultdict(float)
    Q = defaultdict(lambda: defaultdict(float))
    epsilon = eps_start
    history = []

    for ep in range(n_episodes):
        state0 = _reset_state(mdp)
        states = [state0]
        actions = []
        rewards = [0.0]
        done_at = float("inf")
        t = 0

        action = _epsilon_greedy(Q, states[0], mdp.N_ACTIONS, epsilon)
        actions.append(action)

        while True:
            if t < done_at:
                ns, r, done = _step(mdp, states[t], actions[t])
                states.append(ns)
                rewards.append(r)

                if done:
                    done_at = t + 1
                else:
                    a = _epsilon_greedy(Q, ns, mdp.N_ACTIONS, epsilon)
                    actions.append(a)

            tau = t - n + 1

            if tau >= 0:
                if done_at == float("inf"):
                    upper = tau + n
                else:
                    upper = min(tau + n, int(done_at))

                G = sum(
                    gamma ** (i - tau - 1) * rewards[i]
                    for i in range(tau + 1, upper + 1)
                )

                if tau + n < done_at:
                    G += gamma ** n * V[states[tau + n]]

                V[states[tau]] += alpha * (G - V[states[tau]])

                if tau < len(actions):
                    Q[states[tau]][actions[tau]] += alpha * (
                        G - Q[states[tau]].get(actions[tau], 0.0)
                    )

            if tau == done_at - 1:
                break

            if t >= max_steps:
                break

            t += 1

        ep_ret = sum(rewards[1:])
        epsilon = _decay_eps(epsilon, eps_end, eps_decay)
        history.append(ep_ret)

        if (ep + 1) % 1000 == 0:
            avg = float(np.mean(history[-200:]))
            print(
                f"  [TD-{n}-forward] ep {ep+1:5d}/{n_episodes} "
                f"avg_return_200={avg:7.2f} eps={epsilon:.4f}"
            )

    return dict(Q), dict(V), history


# ──────────────────────────────────────────────────────────────
# 6. n-step TD (backward view with traces)
# ──────────────────────────────────────────────────────────────

def td_n_backward(mdp, n=5, n_episodes=5000, alpha=0.1, gamma=0.99,
                  eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
                  max_steps=500):
    """
    n-step TD (backward view) using eligibility traces.
    Accumulating traces; λ is set implicitly via n.
    """
    from collections import defaultdict
    Q = defaultdict(lambda: defaultdict(float))
    epsilon = eps_start
    history = []
    lam = 1.0 - 1.0 / n  # implicit λ from n

    for ep in range(n_episodes):
        state = mdp.start_state
        action = _epsilon_greedy(Q, state, mdp.N_ACTIONS, epsilon)
        E = defaultdict(lambda: defaultdict(float))
        ep_ret = 0.0

        for _ in range(max_steps):
            next_state, reward, done = _step(mdp, state, action)
            next_action = _epsilon_greedy(Q, next_state, mdp.N_ACTIONS, epsilon)

            delta = (reward
                     + gamma * Q[next_state].get(next_action, 0.0) * (1 - int(done))
                     - Q[state].get(action, 0.0))
            E[state][action] = E[state].get(action, 0.0) + 1.0

            for s in list(E.keys()):
                for a in list(E[s].keys()):
                    Q[s][a] += alpha * delta * E[s][a]
                    E[s][a] *= gamma * lam
                    if E[s][a] < 1e-6:
                        del E[s][a]
                if not E[s]:
                    del E[s]

            ep_ret += reward
            state, action = next_state, next_action
            if done:
                break

        epsilon = _decay_eps(epsilon, eps_end, eps_decay)
        history.append(ep_ret)

        if (ep + 1) % 1000 == 0:
            avg = float(np.mean(history[-200:]))
            print(f"  [TD({n})-bwd]  ep {ep+1:5d}/{n_episodes}  "
                  f"avg_ret(200)={avg:7.2f}  ε={epsilon:.4f}")

    return dict(Q), history


# ──────────────────────────────────────────────────────────────
# 7. n-step SARSA forward
# ──────────────────────────────────────────────────────────────

def sarsa_n_forward(mdp, n=5, n_episodes=5000, alpha=0.1, gamma=0.99,
                    eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
                    max_steps=500):
    from collections import defaultdict
    Q = defaultdict(lambda: defaultdict(float))
    epsilon = eps_start
    history = []

    for ep in range(n_episodes):
        state0 = _reset_state(mdp)
        states = [state0]
        actions = [_epsilon_greedy(Q, state0, mdp.N_ACTIONS, epsilon)]
        rewards = [0.0]
        done_at = float("inf")
        t = 0

        while True:
            if t < done_at:
                ns, r, done = _step(mdp, states[t], actions[t])
                states.append(ns)
                rewards.append(r)

                if done:
                    done_at = t + 1
                else:
                    a = _epsilon_greedy(Q, ns, mdp.N_ACTIONS, epsilon)
                    actions.append(a)

            tau = t - n + 1

            if tau >= 0:
                if done_at == float("inf"):
                    upper = tau + n
                else:
                    upper = min(tau + n, int(done_at))

                G = sum(
                    gamma ** (i - tau - 1) * rewards[i]
                    for i in range(tau + 1, upper + 1)
                )

                if tau + n < done_at:
                    G += gamma ** n * Q[states[tau + n]].get(actions[tau + n], 0.0)

                Q[states[tau]][actions[tau]] += alpha * (
                    G - Q[states[tau]].get(actions[tau], 0.0)
                )

            if tau == done_at - 1:
                break

            if t >= max_steps:
                break

            t += 1

        ep_ret = sum(rewards[1:])
        epsilon = _decay_eps(epsilon, eps_end, eps_decay)
        history.append(ep_ret)

        if (ep + 1) % 1000 == 0:
            avg = float(np.mean(history[-200:]))
            print(
                f"  [SARSA-{n}-forward] ep {ep+1:5d}/{n_episodes} "
                f"avg_return_200={avg:7.2f} eps={epsilon:.4f}"
            )

    return dict(Q), history

# ──────────────────────────────────────────────────────────────
# 8. n-step SARSA backward
# ──────────────────────────────────────────────────────────────

def sarsa_n_backward(mdp, n=5, n_episodes=5000, alpha=0.1, gamma=0.99,
                     eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
                     max_steps=500):
    """
    n-step SARSA (backward view) with eligibility traces.
    Equivalent to SARSA(λ) with λ derived from n.
    """
    from collections import defaultdict
    Q = defaultdict(lambda: defaultdict(float))
    epsilon = eps_start
    history = []
    lam = 1.0 - 1.0 / n

    for ep in range(n_episodes):
        state = mdp.start_state
        action = _epsilon_greedy(Q, state, mdp.N_ACTIONS, epsilon)
        E = defaultdict(lambda: defaultdict(float))
        ep_ret = 0.0

        for _ in range(max_steps):
            next_state, reward, done = _step(mdp, state, action)
            next_action = _epsilon_greedy(Q, next_state, mdp.N_ACTIONS, epsilon)

            delta = (reward
                     + gamma * Q[next_state].get(next_action, 0.0) * (1 - int(done))
                     - Q[state].get(action, 0.0))
            E[state][action] = 1.0  # replacing traces

            for s in list(E.keys()):
                for a in list(E[s].keys()):
                    Q[s][a] += alpha * delta * E[s][a]
                    E[s][a] *= gamma * lam
                    if E[s][a] < 1e-6:
                        del E[s][a]
                if not E[s]:
                    del E[s]

            ep_ret += reward
            state, action = next_state, next_action
            if done:
                break

        epsilon = _decay_eps(epsilon, eps_end, eps_decay)
        history.append(ep_ret)

        if (ep + 1) % 1000 == 0:
            avg = float(np.mean(history[-200:]))
            print(f"  [SARSA-{n}-bwd] ep {ep+1:5d}/{n_episodes}  "
                  f"avg_ret(200)={avg:7.2f}  ε={epsilon:.4f}")

    return dict(Q), history


# ──────────────────────────────────────────────────────────────
# Save helpers
# ──────────────────────────────────────────────────────────────

def _save_results(name: str, history: list, Q: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    # Save learning curve (JSON-serialisable)
    with open(os.path.join(out_dir, f"{name}_history.json"), "w") as f:
        json.dump({"algo": name, "returns": history}, f)
    # Save final Q-table summary stats (full table may be huge)
    all_vals = [v for sa in Q.values() for v in sa.values()]
    summary = {
        "algo": name,
        "n_states_visited": len(Q),
        "q_mean": float(np.mean(all_vals)) if all_vals else 0.0,
        "q_max":  float(np.max(all_vals))  if all_vals else 0.0,
        "q_min":  float(np.min(all_vals))  if all_vals else 0.0,
        "final_avg_return_200": float(np.mean(history[-200:])) if len(history) >= 200 else float(np.mean(history)),
    }
    with open(os.path.join(out_dir, f"{name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"    → saved to {out_dir}/{name}_*.json")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

ALGO_MAP = {
    "monte_carlo":     monte_carlo,
    "q_learning":      q_learning,
    "sarsa":           sarsa,
    "sarsa_lambda":    sarsa_lambda,
    "td_n_forward":    td_n_forward,
    "td_n_backward":   td_n_backward,
    "sarsa_n_forward": sarsa_n_forward,
    "sarsa_n_backward":sarsa_n_backward,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="V2 classical RL runner — trains all tabular algorithms on DroneAbstractMDP"
    )
    ap.add_argument("--episodes", type=int, default=8000,
                    help="Training episodes per algorithm (default: 8000)")
    ap.add_argument("--n-step",   type=int, default=5,
                    help="n for n-step methods (default: 5)")
    ap.add_argument("--alpha",    type=float, default=0.1,
                    help="Learning rate (default: 0.1)")
    ap.add_argument("--gamma",    type=float, default=0.99,
                    help="Discount factor (default: 0.99)")
    ap.add_argument("--lam",      type=float, default=0.9,
                    help="λ for SARSA(λ) (default: 0.9)")
    ap.add_argument("--algo",     type=str,   default="all",
                    choices=list(ALGO_MAP.keys()) + ["all"],
                    help="Which algorithm to run (default: all)")
    ap.add_argument("--out",      type=str,   default="results/classical_rl",
                    help="Output directory for results (default: results/classical_rl)")
    ap.add_argument("--seed",     type=int,   default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)

    print("=" * 60)
    print("  V2 Classical RL — DroneAbstractMDP")
    print(f"  episodes={args.episodes}  n={args.n_step}  "
          f"α={args.alpha}  γ={args.gamma}  λ={args.lam}")
    print("=" * 60)

    mdp = DroneAbstractMDP()

    algos_to_run = list(ALGO_MAP.keys()) if args.algo == "all" else [args.algo]

    for name in algos_to_run:
        print(f"\n── {name} ──")
        t0 = time.time()

        if name == "sarsa_lambda":
            Q, history = sarsa_lambda(
                mdp, n_episodes=args.episodes, alpha=args.alpha,
                gamma=args.gamma, lam=args.lam,
            )
        elif name in ("td_n_forward",):
            Q, V, history = td_n_forward(
                mdp, n=args.n_step, n_episodes=args.episodes,
                alpha=args.alpha, gamma=args.gamma,
            )
        elif name in ("td_n_backward", "sarsa_n_forward", "sarsa_n_backward"):
            fn = ALGO_MAP[name]
            result = fn(mdp, n=args.n_step, n_episodes=args.episodes,
                        alpha=args.alpha, gamma=args.gamma)
            Q, history = result[0], result[-1]
        else:
            fn = ALGO_MAP[name]
            Q, history = fn(
                mdp, n_episodes=args.episodes,
                alpha=args.alpha, gamma=args.gamma,
            )

        elapsed = time.time() - t0
        avg_ret = float(np.mean(history[-200:])) if len(history) >= 200 else float(np.mean(history))
        print(f"  Done in {elapsed:.1f}s  |  final avg_return(200)={avg_ret:.2f}")
        _save_results(name, history, Q, args.out)

    print("\n" + "=" * 60)
    print(f"  All results saved to: {args.out}/")
    print("=" * 60)
