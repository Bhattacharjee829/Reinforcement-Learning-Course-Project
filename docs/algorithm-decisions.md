algorithm-decisions.md

DRL Algorithm Selection: Why DQN

This document explains why DQN was chosen as the main deep RL algorithm for the drone navigation project. It also compares DQN to all the other algorithms discussed in the course.

---

Environment Constraints That Drive Algorithm Choice

| Constraint | Implication |

| Discrete action space (5 actions) | Eliminates all continuous-action algorithms |
| Single agent | Eliminates multi-agent methods |
| Moderate state size (17 features) | MLP is enough; CNN or Transformer would be unnecessary |
| Dense reward available (V3 addition) | Policy gradient methods more viable now |
| Limited compute (CPU training) | Eliminates sample-inefficient methods |

---

Algorithm Comparison

DQN — Selected ✅

DQN is an off-policy, value-based method. It learns Q(s,a) for all actions at once by using a replay buffer and a target network.

Why chosen:

* It works directly with discrete action spaces and outputs one Q-value for each action.
* Because it is off-policy, DQN can reuse old transitions with a replay buffer, which makes it sample efficient when training on a CPU.
* DQN builds directly on the Q-learning methods covered in V1 and V2.
* Its failure modes, like overestimation and instability, are well understood and have known solutions such as Double DQN and EMA target updates.

In V3, enhancements include Double DQN to reduce overestimation, EMA soft-target updates to reduce instability, curriculum learning, and dense reward shaping.

---

REINFORCE — Not selected ❌

What it is: On-policy, policy gradient. Samples full episodes and updates policy using cumulative returns.

Why not chosen:

* Since it is on-policy, REINFORCE discards all experience after each update, which makes it very sample inefficient.
* It produces high variance estimates and needs many episodes per update to become stable.
* No natural mechanism for replay buffer reuse
* Struggles with sparse rewards (less of an issue in V3 but historically significant here)

---

Vanilla Actor-Critic — Not selected ❌

What it is: On-policy. Combines a policy network (actor) and value network (critic). Critic reduces variance of the policy gradient estimate.

Why not chosen:

* It is still on-policy and does not use a replay buffer, so it is less sample efficient than DQN.
* Two networks to train simultaneously increases debugging complexity
* Sensitive to relative learning rates of actor vs critic
* DQN with Double DQN reduces variance in a similar way by improving Q-targets, but does not need a separate actor network.
* Compatible with discrete actions, but no advantage over DQN for this problem

---

DDPG (Deep Deterministic Policy Gradient) — Not selected ❌

What it is: Off-policy actor-critic for continuous action spaces. Uses a deterministic policy.

Why not chosen:

* DDPG is designed for continuous action spaces, so it does not work with the discrete 5-action setup used here.
* DDPG has known instability issues, and TD3 was created specifically to address these problems.
* Using DDPG would require a complete redesign of the environment, including making thrust magnitude and direction continuous outputs.

---

TD3 (Twin Delayed DDPG) — Not selected ❌

What it is: Improves DDPG with twin Q-networks (reduces overestimation), delayed policy updates, and target policy smoothing.

Why not chosen:

* TD3 has the same main limitation as DDPG, since it also requires a continuous action space.
* TD3’s overestimation fix is the Double DQN analogue — already incorporated in the DQN implementation
* A discrete action version would not benefit from TD3's delayed actor update mechanism.

---

SAC (Soft Actor-Critic) — Not selected ❌

What it is: Off-policy actor-critic that maximises a entropy-augmented objective, encouraging exploration.

Why not chosen:

* SAC is designed for continuous action spaces, although there are some discrete variants.
* Maximizing entropy helps when exploration is difficult, but in this case, epsilon-greedy exploration with a heuristic warm start already solves the exploration problem well.
* SAC also has more hyperparameters, like temperature α, which require extra tuning.
* Implementing discrete SAC correctly is difficult and not necessary since DQN already works well as a baseline.

---

PPO (Proximal Policy Optimisation) — Not selected ❌

What it is: On-policy policy gradient with clipped surrogate objective to prevent large policy updates.

Why not chosen:

* PPO is on-policy and does not use a replay buffer, which makes it sample inefficient.
* PPO works well for continuous control tasks, but for discrete navigation, DQN with a replay buffer is more efficient.
* PPO might be worth trying if DQN turned out to be unstable, but the V3 DQN with EMA targets is stable.

---

TRPO (Trust Region Policy Optimisation) — Not selected ❌

What it is: On-policy policy gradient that enforces a KL-divergence constraint on policy updates using conjugate gradient optimisation.

WTRPO is computationally expensive because it needs second-order optimization, including conjugate gradient and Hessian-vector products.vector products)

* It is much more complex to implement than PPO and offers similar or worse practical performance.
* Since TRPO is also on-policy, it has the same sample efficiency issues as PPO.
* PPO was created as a simpler and faster version of TRPO, so there is no reason to choose TRPO over PPO, or to choose either one over DQN for this task.

---

Summary Table

Column 1	Column 2	Column 3	Column 4	Column 5
Algorithm	Action Space	On/Off Policy	Selected	Core Reason
DQN	Discrete	Off	✅ Yes	Best fit: discrete + replay buffer + builds on V2
REINFORCE	Any	On	❌ No	Sample inefficient, high variance
Vanilla Actor-Critic	Any	On	❌ No	On-policy, two-network debugging complexity
DDPG	Continuous	Off	❌ No	Requires continuous actions
TD3	Continuous	Off	❌ No	Requires continuous actions
SAC	Continuous	Off	❌ No	Continuous-focused; exploration already handled
PPO	Any	On	❌ No	On-policy, sample inefficient
TRPO	Any	On	❌ No	PPO is a better version of TRPO; still on-policy


