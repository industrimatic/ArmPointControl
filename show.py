import time
import mujoco
import mujoco.viewer

from stable_baselines3 import PPO
from robot_env import RobotEnv
from blocked_robot_env import BlockedRobotEnv

# weight_path = "./weights/reach_hold_v1/best_success_model.zip"
weight_path = "./weights/blocked_v1/best_success_model.zip"
episode_num = 100

if __name__ == "__main__":

    # env = RobotEnv(terminate_on_success=True)
    env = BlockedRobotEnv()
    model = PPO.load(weight_path, device="cpu")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:

        for i in range(episode_num):

            if not viewer.is_running():
                break
            obs, info = env.reset(seed=1000 + i)

            for j in range(env.max_episode_steps):

                if not viewer.is_running():
                    break

                start_time = time.perf_counter()

                action, action_info = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, step_info = env.step(action)

                viewer.sync()

                if terminated or truncated:
                    break

                elapsed = time.perf_counter() - start_time
                sleep_time = env.policy_dt - elapsed

                if sleep_time > 0:
                    time.sleep(sleep_time)

        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)

    env.close()
