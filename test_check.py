from src.envs.drone_continuous_env import DroneContinuousEnv
env = DroneContinuousEnv()
obs, _ = env.reset()
env.x, env.y = env.world.goal
obs, r, term, trunc, info = env.step(4)
print('Base env info:', info)
print('success key present:', 'success' in info)
print('success value:', info.get('success'))