import numpy as np

from stable_baselines3 import PPO
from robot_env import RobotEnv
from blocked_robot_env import BlockedRobotEnv

if __name__ == "__main__":

    # env = RobotEnv(threshold=0.002)
    env = BlockedRobotEnv()

    # PATH = "./weights/resized_lr3e5/best_success_model.zip"
    PATH = "./weights/blocked_v1/best_success_model.zip"

    model = PPO.load(
        PATH,
        device="cpu",
    )

    episodes = 1000

    success_count = 0
    min_distances = []
    final_distances = []

    distance = np.inf

    for i in range(episodes):

        obs, info = env.reset(seed=1000 + i)

        min_distance = np.inf

        for step in range(env.max_episode_steps):

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = env.step(action)

            distance = info["distance"]

            min_distance = min(min_distance, distance)

            if terminated or truncated:
                break

        if info["is_success"]:
            success_count += 1

        min_distances.append(min_distance)
        final_distances.append(distance)

        print(
            f"Episode: {i + 1:3d} | "
            f"Min distance: {min_distance * 1000:.2f} mm | "
            f"Success: {info['is_success']}"
        )

    min_distances = np.array(min_distances)
    final_distances = np.array(final_distances)

    print("=" * 50)

    print("Success rate:", success_count / episodes)

    print(
        "Mean minimum distance (mm):",
        np.mean(min_distances) * 1000,
    )

    print(
        "Mean final distance (mm):",
        np.mean(final_distances) * 1000,
    )

    for threshold in [0.5, 1, 1.5, 2, 3, 5]:

        rate = np.mean(min_distances < threshold / 1000)

        print(f"Reach within {threshold} mm: {rate:.2%}")

    env.close()
