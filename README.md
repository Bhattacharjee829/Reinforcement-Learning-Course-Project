# Drone RL Capstone
**Perception-Aware DQN Navigation in a Continuous 2D Urban Environment**

---

## What This Project Is

A reinforcement learning capstone implementing perception-aware drone path planning.
The drone must navigate from start to goal while avoiding buildings and preferring
visually feature-rich zones over dark, low-information zones.

**Core question:** Can a drone trained with DQN learn to prefer high-information zones
and avoid dark/low-feature regions, producing paths that are safer for VIO/SLAM-based navigation?

---

## Repository Structure

```
drone-rl-capstone/
├── src/
│   ├── envs/
│   │   ├── world_config.py           # Shared map layout (obstacles, zones, start, goal)
│   │   ├── drone_continuous_env.py   # Gymnasium continuous env — main environment
│   │   └── drone_abstract_mdp.py     # Discrete planning layer (same map) — for DP only
│   ├── algorithms/
│   │   ├── dynamic_programming/
│   │   │   ├── policy_iteration.py
│   │   │   └── value_iteration.py
│   │   └── classical_rl/
│   │       ├── q_learning.py         # Off-policy TD(0) control
│   │       ├── monte_carlo.py        # First-visit MC control
│   │       ├── sarsa.py              # SARSA(λ) backward + forward view
│   │       ├── sarsa_n.py            # SARSA(n) forward + backward view
│   │       ├── td_n.py               # TD(n) forward + backward view (V)
│   │       └── td_lambda.py          # TD(λ) forward + backward view (V)
│   ├── agents/
│   │   ├── base_agent.py             # BaseAgent + RandomAgent + HeuristicAgent
│   │   └── dqn_agent.py
│   ├── networks/
│   │   └── dqn_network.py
│   ├── memory/
│   │   └── replay_buffer.py          # FIFO replay with save/load
│   ├── training/
│   │   ├── train_dqn.py
│   │   └── evaluate_dqn.py
│   ├── visualization/
│   │   └── plot_results.py           # All figures + saliency
│   ├── run_env_demo.py
│   ├── run_policy_iteration.py
│   └── run_value_iteration.py        # Also saves policy/V to results/
├── scripts/
│   └── manage_replay_buffer.py       # Replace old experience with new
├── configs/
│   └── dqn_config.yaml
├── docs/
│   ├── mdp-formulation.md
│   ├── algorithm-decisions.md        # Full comparison of all DRL algorithms
│   └── technical-challenges.md
├── results/
│   ├── figures/
│   ├── vi_policy.json                # Saved VI policy kernel
│   └── vi_values.json                # Saved value function
├── checkpoints/
│   └── perception_dqn/
│       ├── config_used.yaml          # Hyperparameters for this run
│       ├── ep500.pt / ep1000.pt ...
│       └── final.pt
├── logs/
└── requirements.txt
```

---

## Environment

Continuous 2D physics simulation. **Not a gridworld.**

| Property | Value |
|----------|-------|
| State | 17-dim: position, velocity, battery, lidar×8, zone quality, goal vector |
| Actions | 5 discrete: UP / DOWN / LEFT / RIGHT / HOVER |
| Map | 100×100 with rectangular building obstacles |
| Zones | Low-info (dark) and High-info (feature-rich) rectangles |
| Physics | Velocity + drag + constant wind + Gaussian noise |
| Battery | Drains per step; episode ends at 0 |
| Lidar | 8 rays; normalized distances to nearest obstacle |

### Why not a toy gridworld
The abstract MDP used for DP is derived from **the same WorldConfig** — same obstacles,
zones, start, goal. It exists only because tabular DP requires finite states.

---

## How to Run

```bash
pip install -r requirements.txt

# V1 — environment sanity check + DP
python -m src.run_env_demo
python -m src.run_value_iteration        # saves results/vi_policy.json
python -m src.run_policy_iteration

# V2 — classical RL (on abstract MDP)


Run from project root:

cd D:\Reinforment_Course_Project\files

Run all V2 classical RL algorithms:

python -B -m src.scripts.run_v2_classical_rl

Run one algorithm only:

python -B -m src.scripts.run_v2_classical_rl --algo monte_carlo
python -B -m src.scripts.run_v2_classical_rl --algo q_learning
python -B -m src.scripts.run_v2_classical_rl --algo sarsa
python -B -m src.scripts.run_v2_classical_rl --algo sarsa_lambda
python -B -m src.scripts.run_v2_classical_rl --algo td_n_forward
python -B -m src.scripts.run_v2_classical_rl --algo td_n_backward
python -B -m src.scripts.run_v2_classical_rl --algo sarsa_n_forward
python -B -m src.scripts.run_v2_classical_rl --algo sarsa_n_backward

Example with custom training episodes and n-step:

python -B -m src.scripts.run_v2_classical_rl --algo td_n_forward --episodes 8000 --n-step 5

Results are saved here:

results/classical_rl/

Each algorithm saves:

algorithm_name_history.json
algorithm_name_summary.json

Example:

results/classical_rl/td_n_forward_history.json
results/classical_rl/td_n_forward_summary.json

Required before running:

1. drone_abstract_mdp.py must include:
   - reset()
   - start_state
   - get_transitions()
   - get_reward()

2. run_v2_classical_rl.py must include:
   - _reset_state(mdp)
   - safe _step(mdp, state, action)
   - fixed td_n_forward()
   - fixed sarsa_n_forward()

3. Run with -B to avoid old Python cache:

python -B -m src.scripts.run_v2_classical_rl --algo td_n_forward
"

# V2 — DQN training
python -m src.training.train_dqn --config configs/dqn_config.yaml --run perception_dqn

# V2 — manage replay buffer (replace old with new)
python scripts/manage_replay_buffer.py \
    --old data/replay/old.pkl \
    --new data/replay/new.pkl \
    --max-size 50000 --replace-ratio 0.8

# V3 — evaluate
python -m src.training.evaluate_dqn --model checkpoints/perception_dqn/final.pt
```

---

## Algorithm Choices

See `docs/algorithm-decisions.md` for full comparison of all eight DRL algorithms
(DQN, REINFORCE, Vanilla AC, DDPG, TD3, PPO, TRPO, SAC).

**Summary:** DQN chosen because action space is discrete; bridges from tabular Q-learning;
replay buffer + target network provide training stability without the complexity of
actor-critic or continuous-action architectures.

---

## Known Limitations

1. Simulation only — no real aerodynamics or sensor noise models
2. Static zones — perception quality fixed per episode
3. Flat observation — larger maps would benefit from CNN over local map image
4. Abstract MDP is a coarse approximation — DP results do not directly transfer to continuous env
5. DQN uses hard target-network copy — exponential moving average (EMA) is a known improvement

---

## Future Work

- POMDP formulation with belief state updates for perception uncertainty
- Recurrent DQN (DRQN) for partial observability without explicit belief state
- Continuous action space redesign → TD3 or SAC
- 3D urban canyon extension
- Curriculum learning with progressive zone coverage and obstacle density

---

## References

- Mnih et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
- Watkins, C. J. C. H. (1989). *Learning from Delayed Rewards* (PhD thesis). University of Cambridge.
- Schulman et al. (2017). Proximal Policy Optimization Algorithms. *arXiv:1707.06347*.
- Haarnoja et al. (2018). Soft Actor-Critic. *arXiv:1801.01290*.
- Silver, D. (2015). *Lectures on Reinforcement Learning*. UCL / DeepMind. [Online course notes]

## Acknowledgements / AI Tools Used

- Claude (Anthropic) was used as a coding and research assistant throughout this project
  for code structure guidance, algorithm explanations, and debugging help.
- All implementation decisions, design choices, and written justifications are the author's own.
