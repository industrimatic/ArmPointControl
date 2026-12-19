import numpy as np
from mg400_api.MG400 import MG400_api


class RealRobotEnv:

    def __init__(self, arm: MG400_api, goal):
        self.arm = arm
        self.goal = np.array(goal, dtype=np.float32)
        self.max_delta = np.deg2rad(5)
        self.distance_threshold = 0.002

    def _get_joints(self):
        angles = self.arm.get_angles()[:4]
        joints = np.deg2rad(angles)

        return joints

    def _get_tcp(self):
        pose = self.arm.get_pos()
        tcp = np.array(pose[:3], dtype=np.float64)

        tcp = tcp / 1000  # mm->m
        tcp[2] += 0.224

        return tcp

    def _get_obs(self):
        joints = self._get_joints()
        arm_speeds = np.zeros(4)
        tcp = self._get_tcp()
        delta = self.goal - tcp

        obs = np.concatenate([joints, arm_speeds, tcp, delta])

        return obs.astype(np.float32)


if __name__ == "__main__":

    arm = MG400_api()
    goal = [0.3, -0.05, 0.25]

    env = RealRobotEnv(arm, goal)

    obs = env._get_obs()

    print("Joints:", obs[:4])
    print("Velocity:", obs[4:8])
    print("TCP:", obs[8:11])
    print("Delta:", obs[11:14])
    print("Shape:", obs.shape)

    arm.close()
