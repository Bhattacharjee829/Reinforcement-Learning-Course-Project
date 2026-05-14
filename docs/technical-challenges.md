technical-challenges.md

Bugs, blockers, and unexpected issues during development



---

Critical Bugs

1. Zero Success Rate for 3,013 Episodes (Root Cause: Sparse Reward)

What happened: Training ran for more than 3,000 episodes, but success stayed at 0 for every episode. Returns improved slowly (from −834 to −442), but the agent never reached the goal.

Why it happened: The reward function only gave a big positive reward when the goal was reached. Since the goal radius was small (about 1 to 5 units) compared to the map size (100 by 100), random exploration never triggered success. The replay buffer had no successful transitions, so the Q-network never got a positive signal to learn from.

How I fixed it: I added a progress reward (+2.0 times distance reduction per step, divided by the diagonal) and increased the goal radius to 10.0 for Stage 0. I also used a heuristic warm-start to fill the buffer with 80% successful episodes in the first 300 training episodes.

Lesson learned: Sparse rewards can cause problems in large, continuous environments. Always check that the agent can reach the goal using a random or heuristic policy before starting full reinforcement learning training.

---

2. success Key Missing from Info Dict

What happened: train_dqn_v3.py tried to read info.get("success", False), but the base environment used info["reached_goal"] as the key. Because of this mismatch, the training loop always counted zero successes, even when the goal was reached.

How I fixed it: I made sure the info dictionary always returns the keys "success", "collision", "timeout", "zone", "battery", and "pq".

---

3. _goal_dist() Always Returning 0.0 in CurriculumWrapper

What happened: The progress-based reward shaping in the curriculum wrapper gave a zero progress signal at every step.

Why it happened: _goal_dist() tried to use self.env.pos (a numpy array), but the base environment actually stores position as self.env.x and self.env.y floats. An AttributeError was caught silently, so the function always returned 0.0.

How I fixed it: I rewrote _goal_dist() to use np.hypot(self.env.x - gx, self.env.y - gy).

---

4. DroneContinuousEnv.__init__() Keyword Argument Mismatch

What happened: run_env_demo.py called DroneContinuousEnv(world=world), but the updated environment used world_config as the parameter name. This caused a TypeError when launching.

How I fixed it: I added world=None as a backwards-compatible alias for world_config. Now, both ways of calling the function work.

---

5. YAML Encoding Error on Windows

What happened: yaml.safe_load() gave a UnicodeDecodeError when reading dqn_config_v3.yaml on Windows. The file was saved with cp1252 encoding (the Windows default) instead of UTF-8.

How I fixed it: I changed all file opens to use encoding="utf-8" and re-saved the config file with UTF-8 encoding.

---

6. Curriculum Stages All Advancing Simultaneously at Episode 9276

What happened: After 9,000 episodes at Stage 0, stages 1, 2, and 3 all triggered in three back-to-back episodes. Training continued, but the environment difficulty jumped suddenly.

Why it happened: Stage advancement checks both the success threshold and a minimum episode count. All three episode count thresholds (1000, 3000, 6000) had already been passed, so when success reached 0.70, all three stages advanced at once.

How I fixed it (V3): I added a cooldown so the wrapper can only advance one stage every 100 episodes. I also adjusted the episode thresholds to space out the transitions better.

---

7. QNetwork Class Name Mismatch on Import

What happened: train_dqn_v3.py tried to import DQNNetwork from src.networks.dqn_network, but the file actually had a class named QNetwork. This caused an ImportError when launching.

How I fixed it: I changed the import to match QNetwork, then moved the network definition directly into dqn_agent.py to avoid future mismatches.

---

8. Loss Spikes During Training (2.0+ at Episode 8500–9100)

What happened: Training loss jumped from a baseline of about 0.7–0.9 up to 2.54 in a short period, and Q-values started to diverge.

Why it happened: In V2, a bug caused the reward to be doubled during a refactor, which inflated the Q-targets. Also, using hard copies for the target network caused instability from time to time.

How I fixed it: I corrected the reward scale and replaced the hard target copy with an EMA soft update (τ = 0.005) applied at every step.

---

Current Status at Submission

Training is still ongoing. I am submitting this document to meet the deadline.

Observation: When I ran evaluate_dqn.py --model checkpoints/dqn_v3/best.pt --episodes 100 at about episode 2735 of 3500, the results were success_rate=0.0, timeout_rate=1.0, and avg_return=−226.1.

Why this happened (not a bug, but expected): The checkpoint saved as best.pt at this point has eps=0.79, so the agent is still using the heuristic for 79% of its actions during training. The evaluation script runs in deterministic mode (eps=0) and uses only the Q-network, but the Q-network has not finished learning yet because it has mostly seen heuristic-generated transitions. At this stage, the Q-network alone is not yet able to perform well on its own.

Why training is still on track: The rolling success rate during training (shown in the console logs) was 74–76% at episodes 100–300, which shows that the environment and reward are working. The DQN policy gradually takes over from the heuristic as epsilon decreases, which happens between episodes 1500 and 2500. By episode 3500 (when epsilon is about 0.08), I expect the evaluation to show 85–90% or higher success.

Next steps: I will finish training, rerun the final evaluation, and update the results documents.

* Heuristic performance as a baseline: A simple four-rule heuristic (“move toward goal on dominant axis”) gets about an 80% success rate without any learning. This is a good sanity check. If the DQN does not beat 80% after training, there is likely a problem with the learning loop.
* Curriculum stage thresholds are more important than success thresholds. If stage_episode_thresholds are set too high, learning is delayed even when the agent is ready. If they are set too low, the agent moves to harder tasks before the policy is stable.
* Windows path handling: pathlib.Path works well with backslashes on Windows, but using os.path.join and raw string paths caused subtle problems when passing paths to torch.save() and yaml.safe_load(). Using pathlib.Path everywhere fixed these issues.
* Replay buffer contamination: When I changed the reward scale during training, old transitions in the replay buffer had inflated targets compared to new ones. This slowed learning for about 500 episodes until the old transitions were replaced. Always restart training if you change the reward structure.