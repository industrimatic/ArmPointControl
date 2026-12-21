import numpy as np
import time

from stable_baselines3 import PPO
from mg400_api.MG400 import MG400_api
from deploy.real_env import RealRobotEnv

if __name__ == "__main__":

    weight_path = "./weights/blocked_v1/best_success_model.zip"
    model = PPO.load(weight_path, device="cpu")

    arm = MG400_api()
    try:
        goal = [0.3, -0.05, 0.25]
        env = RealRobotEnv(arm, goal)

        env.arm.enable()
        env.arm.reset_pos()

        obs = env._get_obs()

        current_joints = obs[:4].copy()
        current_tcp = obs[8:11].copy()
        current_distance = np.linalg.norm(obs[11:14])

        action, _ = model.predict(obs, deterministic=True)

        target_joints = env._action_to_ctrl(action, current_joints)

        print("Action:", action)
        print("Current joints:", np.rad2deg(current_joints))
        print("Target joints:", np.rad2deg(target_joints))
        print("Current TCP:", current_tcp)
        print(f"Distance before: {current_distance * 1000:.3f} mm")

        start_time = time.perf_counter()

        next_obs, distance_after, success = env.step(action, current_joints)

        elapsed_time = time.perf_counter() - start_time

        after_joints = next_obs[:4].copy()
        after_tcp = next_obs[8:11].copy()
        joint_error = target_joints - after_joints
        joint_error_degree = np.rad2deg(joint_error)
        distance_error = current_distance - distance_after

        print("Actual joints:", np.rad2deg(after_joints))
        print("Joint error:", joint_error_degree)
        print("Actual TCP:", after_tcp)

        print(f"Distance after: {distance_after * 1000:.3f} mm")
        print(f"Distance change: {distance_error * 1000:.3f} mm")
        print(f"Elapsed time: {elapsed_time:.3f} s")
        print("Success:", success)

    finally:
        arm.close()
