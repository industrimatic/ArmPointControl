import numpy as np

from stable_baselines3 import PPO
from deploy.real_env import RealRobotEnv
from mg400_api.MG400 import MG400_api

if __name__ == "__main__":

    max_step = 300
    goal = [0.3, -0.05, 0.25]
    weight_path = "./weights/blocked_v1/best_success_model.zip"
    model = PPO.load(weight_path)

    arm = MG400_api()
    try:
        arm.enable()
        env = RealRobotEnv(arm, goal)

        obs = env._get_obs()
        distance = np.linalg.norm(obs[11:14])
        if distance < env.distance_threshold:
            exit()

        for step in range(1, max_step + 1):

            current_joints = obs[:4].copy()

            action, _ = model.predict(obs, deterministic=True)

            obs, next_distance, success = env.step(action, current_joints)

            print(
                f"Step: {step:03d} | Distance: {next_distance*1000:.3f} mm | Success: {success}"
            )

            if success:
                break

    finally:
        arm.close()
