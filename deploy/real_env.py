import numpy as np
from mg400_api.MG400 import MG400_api


class RealRobotEnv:

    def __init__(self, arm: MG400_api, goal):
        self.arm = arm
        self.goal = np.array(goal, dtype=np.float32)
        self.max_delta = np.deg2rad(5)
        self.distance_threshold = 0.002

        self.control_low = np.deg2rad([-30, -25, -25, -360])
        self.control_high = np.deg2rad([0, 85, 105, 360])
        self.elbow_limit = np.deg2rad(60)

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

        if obs.shape != (14,):
            raise ValueError("观测维度错误")

        if not np.all(np.isfinite(obs)):
            raise ValueError("观测包含 NaN 或 Inf")

        return obs.astype(np.float32)

    def _action_to_ctrl(self, action, current_joints):

        action = np.asarray(action, dtype=np.float64)

        if action.shape != (4,):
            raise ValueError("动作维度错误")

        if not np.all(np.isfinite(action)):
            raise ValueError("动作包含 NaN 或 Inf")

        if not np.all(np.isfinite(current_joints)):
            raise ValueError("关节反馈包含 NaN 或 Inf")

        if current_joints.shape != (4,):
            raise ValueError("关节反馈维度错误")

        action = np.clip(action, -1.0, 1.0)
        delta = action * self.max_delta
        target_joints = delta + current_joints

        ctrl = np.clip(target_joints, self.control_low, self.control_high)

        j2 = ctrl[1]

        j3_low = max(
            self.control_low[2],
            j2 - self.elbow_limit,
            current_joints[2] - self.max_delta,
        )

        j3_high = min(
            self.control_high[2],
            j2 + self.elbow_limit,
            current_joints[2] + self.max_delta,
        )

        if j3_low > j3_high:
            raise ValueError("不存在合法的 J3 目标角度")

        ctrl[2] = np.clip(ctrl[2], j3_low, j3_high)

        return ctrl

    def step(self, action, current_joints):

        ctrl = self._action_to_ctrl(action, current_joints)

        target_degree = np.rad2deg(ctrl)
        self.arm.move_by_angles(*target_degree)

        obs = self._get_obs()

        distance = float(np.linalg.norm(obs[11:14]))
        success = bool(distance < self.distance_threshold)

        return obs, distance, success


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
