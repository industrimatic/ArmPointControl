import numpy as np

from stable_baselines3 import PPO
from mg400_api.MG400 import MG400_api
from deploy.real_env import RealRobotEnv

if __name__ == "__main__":

    weight_path = "./weights/blocked_v1/best_success_model.zip"
    model = PPO.load(weight_path, device="cpu")

    arm = MG400_api()
    goal = [0.3, -0.05, 0.25]
    env = RealRobotEnv(arm, goal)

    obs = env._get_obs()
    action, _ = model.predict(obs, deterministic=True)
    current_joints = obs[:4].copy()
    target_joints = env._action_to_ctrl(action, current_joints)
    delta = target_joints - current_joints
    distance = np.linalg.norm(obs[11:14])

    print("Observation:", obs)
    print("Action:", action)
    print("Current joints:", np.rad2deg(current_joints))
    print("Delta joints:", np.rad2deg(delta))
    print("Target joints:", np.rad2deg(target_joints))
    print(f"Distance: {distance * 1000:.3f} mm")

    arm.close()
