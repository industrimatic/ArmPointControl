import time
import mujoco
import mujoco.viewer
import numpy as np

from stable_baselines3 import PPO
from robot_env import RobotEnv
from blocked_robot_env import BlockedRobotEnv

# weight_path = "./weights/resized_lr3e5/best_success_model.zip"
weight_path = "./weights/blocked_v1/best_success_model.zip"

if __name__ == "__main__":

    # env = RobotEnv()
    env = BlockedRobotEnv()

    model = PPO.load(weight_path, device="cpu")

    # hard seed = 1048
    obs, info = env.reset(seed=1042)

    print(f"Init Joints: {np.rad2deg(env._get_joints())}")
    print(f"Goal: {1000*env.goal}")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:

        for i in range(env.max_episode_steps):

            if not viewer.is_running():
                break

            start_time = time.perf_counter()

            action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)

            viewer.sync()

            print(
                f"Step: {i + 1:3d} | "
                f"Distance: {info['distance'] * 1000:.3f} mm | "
                f"Reward: {reward:.4f} | "
            )
            print(f"Joints: {np.rad2deg(env._get_joints())}")

            if terminated or truncated:
                print("Success:", info["is_success"])
                break

            elapsed = time.perf_counter() - start_time
            sleep_time = env.policy_dt - elapsed

            if sleep_time > 0:
                time.sleep(sleep_time)

        # 保留 Viewer，观察最终姿态
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)

    env.close()
