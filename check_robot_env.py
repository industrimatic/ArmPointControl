from robot_env import RobotEnv
from stable_baselines3.common.env_checker import check_env
import numpy as np

env = RobotEnv()
check_env(env, warn=True)
print("[info] env check passed")

obs, info = env.reset()
env.action_space.seed(42)

min_distance = np.linalg.norm(env.goal - env.data.site("tcp").xpos)

for i in range(env.max_episode_steps):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    min_distance = min(min_distance, info["distance"])

    # 检查 Observation 和 Reward
    assert np.all(np.isfinite(obs))
    assert np.isfinite(reward)
    assert env.observation_space.contains(obs)

    # 检查 MuJoCo 的内部状态
    assert np.all(np.isfinite(env.data.qpos))
    assert np.all(np.isfinite(env.data.qvel))

    # 检查仿真时间是否正常推进
    expected_time = (i + 1) * env.policy_dt
    assert np.isclose(env.data.time, expected_time)

    if i % 10 == 0 or terminated or truncated:
        print(
            f"Step: {i + 1:3d} | "
            f"Time: {env.data.time:.3f} | "
            f"Distance: {info['distance']:.4f} | "
            f"Reward: {reward:.4f}"
        )

    if terminated or truncated:
        break

print("Minimum distance:", min_distance)
env.close()
