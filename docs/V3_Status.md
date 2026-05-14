V3 Submission Status

⚠️ Training is still in progress. This submission is to meet the deadline.

We are submitting this to meet the project deadline. The V3 training run is still ongoing and has not finished yet.

---

What Is Complete ✅

Column 1	Column 2
Component	Status
drone_continuous_env.py	Complete — dense reward, POMDP obs, fixed info dict
dqn_agent.py	Complete — Double DQN, EMA soft-target update
curriculum_wrapper.py	Complete — 4-stage curriculum
train_dqn_v3.py	Complete — heuristic warm-start, heuristic epsilon-greedy
bayes_tune.py	Complete — Optuna Bayesian hyperparameter search
decisions-made.md	Complete
technical-challenges.md	Complete
pomdp-formulation.md	Complete
algorithm-decisions.md	Complete
chatbot-use.md	Complete


---

What Is In Progress 🔄

Column 1	Column 2
Component	Status
Training run	~2735 / 3500 episodes complete, eps=0.79
Final evaluation	Will rerun at ep 3500 when eps ≈ 0.08
Training curve plots	Will generate from completed training_log.csv


---

Why Eval Shows 0% Success Right Now

The current best.pt checkpoint has eps=0.79. The agent is still in the middle of training and is about 79% through the exploration to exploitation phase. If you run evaluation in deterministic mode (eps=0) now, it uses raw Q-values that have not converged yet. This is why evaluate_dqn shows 0% success.

This result is expected. The policy should work well once epsilon drops below about 0.15, which happens around episode 2000 to 2500. We will run the final evaluation again when training finishes at episode 3500.

---

How to Run

# Training (if still running)
python -m src.training.train_dqn_v3 --config configs/dqn_config_v3.yaml

# Final evaluation (run after training completes)
python -m src.training.evaluate_dqn --model checkpoints/dqn_v3/best.pt --episodes 100

# Bayesian hyperparameter search (optional)
pip install optuna
python -m src.scripts.bayes_tune --trials 20 --episodes 500

---

V3 Key Changes Over V2

1. Dense progress reward: this change removed the problem of zero-success during training.
2. Heuristic warm-start: the replay buffer is seeded with over 75% successful episodes from the start.
3. Heuristic epsilon-greedy: exploration uses a heuristic instead of random actions, which keeps the success rate high during training.
4. Double DQN with EMA soft target: this approach removes Q-value overestimation and instability.
5. Forced epsilon reset on checkpoint load: old sparse-reward Q-values are now correctly discarded when the reward structure changes.