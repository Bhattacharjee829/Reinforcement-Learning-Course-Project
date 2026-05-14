#decisions-made.md

#What Was Implemented ✅

1. Dense Reward Shaping with Progress Signal

Decision: Replaced sparse success-only reward with a dense progress reward: +2.0 × (prev_dist − curr_dist) / diagonal every step, plus +200 success bonus, −100 collision penalty, −0.3 step penalty.

Why: With the original sparse reward, the agent never found the goal in 3,013 episodes, so the Q-network had nothing positive to learn from. Dense shaping gives the agent feedback at every step, while keeping the environment realistic.

Trade-off acknowledged: Dense shaping can introduce reward hacking — an agent could learn to oscillate back and forth, collecting small progress rewards without reaching the goal. This was mitigated by the step penalty (−0.3) which makes oscillation unprofitable.

1. Curriculum Learning (4-Stage Difficulty Progression)

Decision: Implemented CurriculumWrapper with 4 stages. Stage 0: no obstacles, goal radius 10.0. Stages 1–3: progressively add obstacles and shrink goal radius. Stage advances when rolling 200-episode success rate ≥ 70%.

Why: Starting DQN on the hardest version of the environment, with full obstacles and a small goal radius, was the main reason for training failure in V1 and V2. Curriculum learning is a standard solution in RL for navigation tasks: begin with easier settings and add difficulty as the agent improves.

Why not skipped: The instructor specifically mentioned curriculum learning as a relevant technique for single-agent environments. It directly addresses the hardest unsolved problem in this project.

1. Heuristic Warm-Start (First 300 Episodes)

Decision: During the first 300 training episodes, 70% of actions come from a simple heuristic (move toward goal on dominant axis) and 30% are random. After episode 300, the agent transitions to full epsilon-greedy DQN policy.

Why: Bootstrapping the replay buffer with successful trajectories is critical for DQN to begin learning. A heuristic warm-start ensures the buffer contains goal-reaching experiences from episode 1. Validated empirically: 80% success rate in the first 50 warm-start episodes.

Why not pure heuristic: The heuristic is not a learned policy and fails in obstacle-dense environments. It is used only to seed the buffer, not as the final policy.

---

4. Double DQN with EMA Soft Target Update

Decision: Replaced hard target network copy with EMA soft update (τ = 0.005) applied every step. Using Double DQN (online network selects action, target network evaluates it).

Why: Hard target updates cause instability in Q-value estimates because the target shifts suddenly after every N steps. EMA allows target values to change smoothly, which consistently reduces training variance according to the literature. Double DQN helps reduce Q-value overestimation, which was seen in the V2 training logs when loss spiked above 2.5.

---

5. POMDP Formalization

Decision: Formally characterized the environment as a POMDP (Partially Observable MDP) in docs/pomdp-formulation.md.

Why: The environment already uses partial observability through perception quality zones. The drone’s sensor quality drops in low-information areas, and the 8-ray lidar only gives local obstacle information, not the full map. Calling this a POMDP is accurate and not just an afterthought. The instructor also pointed out that POMDP is relevant for single-agent environments.

What was NOT implemented: A belief-state update (particle filter or Kalman filter over the hidden state). Full POMDP solvers (SARSOP, PBVI) require a discrete belief space that is computationally intractable for a continuous 2D navigation domain. DQN implicitly handles partial observability by learning compact state representations from observations.

---

6. Bayesian Hyperparameter Tuning

Decision: Implemented scripts/bayes_tune.py using Optuna to tune the four most impactful DQN hyperparameters: learning rate, batch size, epsilon decay, and tau.

Why: The instructor specifically mentioned this as important for single-agent environments. Manual hyperparameter searches in earlier runs took hours. Bayesian optimization explores the hyperparameter space more efficiently by building a model of the objective function, so it needs far fewer trials than grid search.

Scope: 20 Optuna trials over 500 training episodes each. This is enough to identify a good region, not an exhaustive search.

---

What Was NOT Implemented ❌

1. Multi-Agent / Swarm Coordination

Decision: Not implemented.

Justification: The rubric says, “An environment centered on a main protagonist does not necessarily benefit from swarm/coordination implementations.” This project focuses on a single-drone navigation task. Adding swarm behavior would mean redesigning the environment, observation space, and reward function from the ground up. There is no scientific or practical reason to use multi-agent behavior when the goal is to navigate one drone from start to finish.

---

2. Recurrent DQN (DRQN) / Attention Mechanisms

Decision: Not implemented.

Justification: DRQN adds an LSTM layer before the Q-head to keep a hidden state across timesteps. While this could help with POMDPs, DRQN needs much more training time and is harder to debug. The current DQN already handles partial observability through the 8-ray lidar and perception quality in the observation vector. Adding DRQN would only give a small benefit and is not justified for this project.

---

3. Continuous Action Space (TD3 / SAC)

Decision: Not implemented.

Justification: Switching to a continuous action space with 6-DOF thrust commands would mean replacing the whole DQN setup with TD3 or SAC, redesigning the physics model, and retraining everything. The current 5-action space (UP, DOWN, LEFT, RIGHT, HOVER) gives enough control for 2D navigation and uses the DQN architecture from V1 and V2. Since the instructor graded progress across versions, it would not make sense to change the architecture for V3.

---

4. Isaac Sim / 3D Extension

Decision: Not implemented.

Justification: The project has been a 2D simulation since V1. Moving to Isaac Sim would need Omniverse installation, USD scene creation, sensor plugin setup, and a full environment rewrite. This would take several weeks and is beyond the scope of a V3 extension.

---

5. Full POMDP Solver (SARSOP / PBVI)

Decision: Not implemented.

Justification: These algorithms need a discrete, finite belief space and clear transition and observation models. The drone environment has an infinite state space. Using SARSOP would mean heavy discretization, which would remove the physics-based features of the environment. DQN with partial observations is the right approach for this type of problem.

---

Summary Table

| Feature | Status | Core Reason |
| Dense reward shaping | ✅ Done | Zero successes with sparse reward |
| Curriculum learning | ✅ Done | Required to make task learnable |
| Heuristic warm-start | ✅ Done | Bootstraps replay buffer with successes |
| Double DQN + EMA | ✅ Done | Reduces overestimation + training instability |
| POMDP formalization | ✅ Done | Accurate characterization of existing env |
| Bayesian hyperparameter tuning | ✅ Done | Professor called out as relevant |
| Multi-agent / swarm | ❌ Skipped | Single protagonist, not relevant |
| DRQN / attention | ❌ Skipped | Marginal gain, high training cost |
| Continuous actions (TD3/SAC) | ❌ Skipped | Full architecture rewrite not warranted |
| Isaac Sim 3D | ❌ Skipped | Out of scope for 2D project |
| SARSOP / PBVI solver | ❌ Skipped | Intractable on continuous state space |

