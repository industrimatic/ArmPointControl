import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from robot_env import RobotEnv

if __name__ == "__main__":

    weight_path = "./weights/resized_lr3e5/best_success_model.zip"

    env = RobotEnv(
        threshold=0.002,
        terminate_on_success=False,
    )

    model = PPO.load(
        weight_path,
        device="cpu",
    )

    obs, info = env.reset(seed=1000)

    distances = []

    for step in range(env.max_episode_steps):

        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        obs, reward, terminated, truncated, info = env.step(action)

        distance = info["distance"]

        distances.append(distance)

        if terminated or truncated:
            break

    distances = np.array(distances)

    times = np.arange(1, len(distances) + 1) * env.policy_dt

    distances_mm = distances * 1000

    print(distances_mm)

    plt.plot(times, distances_mm, label="TCP distance")

    plt.axhline(
        y=2.0,
        color="red",
        linestyle="--",
        label="Success threshold",
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Distance (mm)")
    plt.legend()
    plt.grid()
    plt.show()

    env.close()
