import numpy as np
import mujoco

from blocked_robot_env import BlockedRobotEnv
from mg400_api.MG400 import MG400_api


def check_pose(env: BlockedRobotEnv, arm: MG400_api):

    real_angles = np.array(arm.get_angles())[:4]
    real_joints = np.deg2rad(real_angles)
    real_tcp = np.array(arm.get_pos()[:3])

    env._set_joints(real_joints)
    mujoco.mj_forward(env.model, env.data)

    sim_tcp = env._get_tcp()
    sim_origin = env.data.site("robot_origin").xpos.copy()

    sim_tcp = (sim_tcp - sim_origin) * 1000

    error = sim_tcp - real_tcp
    distance = np.linalg.norm(error)

    print("Real angles:", real_angles)
    print("Real TCP:", real_tcp)
    print("Sim TCP:", sim_tcp)
    print("Error:", error)
    print(f"Distance: {distance:.4f} mm")


if __name__ == "__main__":
    blocked_env = BlockedRobotEnv()
    arm = MG400_api()
    arm.enable()
    arm.move_by_angles(0, 0, 0, 0)
    try:
        check_pose(blocked_env, arm)

    finally:

        arm.close()
        blocked_env.close()
