pomdp-formulation.md

POMDP Formulation of the Drone Navigation Environment

---

Why This Is a POMDP, Not an MDP

In a standard MDP, the agent can always see the true state of the system. However, in the drone navigation environment, this is not the case for two main reasons:

1. The drone’s lidar only provides information about nearby obstacles. Its 8-ray lidar can detect obstacles up to 20 units away, but anything beyond that distance or the overall map layout remains hidden to the drone.
2. Observation reliability drops in certain areas. When the drone is in a low-information zone, its perception quality drops to 0.1, making its readings of position and environment much noisier. This leads to partial and unpredictable observability.

Because of these factors, the drone navigation problem is best described as a Partially Observable Markov Decision Process (POMDP).

Formal POMDP Definition

A POMDP is defined by the tuple (S, A, T, R, Ω, O, γ):

S — State Space

The true state of the drone is:

s = (x, y, vx, vy, battery, obstacle_map, wind_field)

* (x, y) — true position in ℝ² ∈ [0, 100] × [0, 100]
* (vx, vy) — true velocity ∈ [−5, 5]²
* battery — remaining energy ∈ [0, 1]
* obstacle_map — full binary occupancy grid (not observed directly)
* wind_field — constant but unknown wind vector

The state space is continuous and has infinitely many dimensions because of the obstacle map.

A — Action Space

The action space is discrete, with five possible actions: UP, DOWN, LEFT, RIGHT, and HOVER.

T — Transition Function

The transition function T(s' | s, a) is random because of several factors:

* Gaussian transition noise: N(0, σ²) added to acceleration each step
* Wind perturbation: constant bias (wx, wy) added to acceleration
* Wall and obstacle collision: deterministic position clip + velocity reversal

R — Reward Function

R(s, a) = +2.0 × (prev_dist − curr_dist) / diag    [progress]
         − 0.3                                       [step penalty]
         − 1.0  if battery < 0.15                   [battery warning]
         − 100.0 if collision                        [collision]
         + 200.0 if dist < goal_radius               [success]

Ω — Observation Space

The agent receives a 17-dimensional observation vector:

o = [x/W, y/H, vx/ms, vy/ms, battery, pq, lidar×8, rel_gx, rel_gy, dist_goal]

This observation does not perfectly reflect the true state for several reasons:

* Lidar covers only a 20-unit radius (≈ 14% of map area)
* Perception quality (pq) depends on the zone and is lower in areas with more uncertainty.
* The velocity provided is just a scalar reading, not a true inertial measurement.

O — Observation Function

O(o | s, a) maps the true state to observations:

* Position: x_obs = x + N(0, (1−pq) × σ_pos). This measurement is noisier in areas with less information.
* Lidar: exact ray-casting to closest obstacle within 20 units, zero noise
* Battery: exact readout (no noise)

γ — Discount Factor

γ = 0.99. This high discount factor encourages the agent to focus on reaching long-term goals.

Belief State

In a complete POMDP solver, the agent would keep a belief state b(s), which is a probability distribution over all possible true states. This belief is updated using Bayes’ theorem after each observation:

b'(s') ∝ O(o | s', a) × Σ_s T(s' | s, a) × b(s)

This approach is not used here. Tracking the full belief state is not practical for a continuous state space unless strong assumptions are made, such as using Gaussian beliefs for Kalman filtering or particle approximations.

How DQN Handles Partial Observability

Rather than tracking beliefs directly, DQN deals with partial observability in the following ways:

1. It treats the observation as a stand-in for the true state. The network learns a function Q(o, a) that maps observations directly to action values. If the observation contains enough information, the network can pick out the important features.
2. The lidar data in the observation vector gives the network information about nearby obstacles, which is the most important detail for safe navigation.
3. Perception quality is included as a feature (pq in obs[5]), so the network knows when it is in a less reliable area and can adjust its policy accordingly.

Limitations

* The DQN does not remember information from previous steps. Since it has no recurrent part, it cannot keep track of obstacles that were seen earlier but are now out of range. Using a Recurrent DQN (DRQN) with LSTM could solve this problem.
* The network does not estimate uncertainty directly. Its Q-values do not show how unsure it is about parts of the state it cannot see.

Connection to Course Material

Column 1	Column 2
POMDP Concept	Implementation
Partial observability	Lidar range limit + perception quality zones
Stochastic transitions	Gaussian noise + wind
Observation function	Ray-casting + zone-dependent noise
Belief state (approximate)	Implicit in DQN hidden representations
POMDP solver (approximate)	DQN with dense reward shaping
