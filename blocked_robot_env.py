import gymnasium as gym
import numpy as np
import mujoco


class BlockedRobotEnv(gym.Env):
    def __init__(
        self,
        model_path: str = "./Model/scene.xml",
        goal: tuple[float, float, float] = (0.3, 0.1, 0.25),
        threshold: float = 0.002,
        terminate_on_success: bool = True,
    ):
        super().__init__()

        self.model_path = model_path
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)

        self.sim_dt = self.model.opt.timestep
        self.decimation = 20
        self.policy_dt = self.sim_dt * self.decimation

        self.joint_names = ["J1", "J2", "J3", "J4"]

        self.control_low = self.model.actuator_ctrlrange[:, 0]
        self.control_high = self.model.actuator_ctrlrange[:, 1]

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        self.goal = np.array(goal, dtype=np.float32)
        self.step_count = 0
        self.distance_threshold = threshold  # unit: m
        self.max_episode_steps = 250
        self.max_delta = np.deg2rad(5)  # unit: degree
        self.terminate_on_success = terminate_on_success

        mujoco.mj_forward(self.model, self.data)

    def _set_joints(self, q):

        # q: np类型,弧度
        q1, q2, q3, q4 = q

        for name, angle in zip(self.joint_names, q):
            self.data.joint(name).qpos[0] = angle

        self.data.joint("elbow").qpos[0] = q3 - q2
        self.data.joint("level").qpos[0] = -q3
        self.data.joint("rear_shoulder").qpos[0] = q2
        self.data.joint("rear_level").qpos[0] = -q2

        self.data.qvel[:] = 0.0

        self.data.ctrl[:] = q

    def _get_joints(self):
        # 返回弧度

        joints = np.array([self.data.joint(name).qpos[0] for name in self.joint_names])
        return joints

    def _sample_joints(self):

        elbow_limit = np.deg2rad(60)

        while True:

            joints = self.np_random.uniform(
                low=self.control_low, high=self.control_high
            )
            q1, q2, q3, q4 = joints
            elbow = q3 - q2

            if abs(elbow) <= elbow_limit:
                break

        p = self.np_random.random()

        if p < 0.1:
            joints[0] = self.np_random.uniform(np.deg2rad(-160), np.deg2rad(-140))

        elif p < 0.2:
            joints[0] = self.np_random.uniform(np.deg2rad(140), np.deg2rad(160))

        return joints

    def _get_obs(self):

        arm_angles = self._get_joints()
        arm_speeds = np.array(
            [self.data.joint(name).qvel[0] for name in self.joint_names]
        )
        tcp = self.data.site("tcp").xpos.copy()
        delta = self.goal - tcp

        return np.concatenate([arm_angles, arm_speeds, tcp, delta]).astype(np.float32)

    def _get_tcp(self):
        tcp = self.data.site("tcp").xpos.copy()
        return tcp

    def _action_to_ctrl(self, action):

        # action be like [0,0,0,0]
        action = np.clip(action, -1.0, 1.0)

        current_joints = self._get_joints()
        delta = action * self.max_delta

        ctrl = current_joints + delta
        ctrl = np.clip(ctrl, self.control_low, self.control_high)

        elbow_limit = np.deg2rad(60)
        j2 = ctrl[1]

        j3_low = max(
            self.control_low[2],
            j2 - elbow_limit,
            current_joints[2] - self.max_delta,
        )

        j3_high = min(
            self.control_high[2],
            j2 + elbow_limit,
            current_joints[2] + self.max_delta,
        )

        ctrl[2] = np.clip(ctrl[2], j3_low, j3_high)

        return ctrl

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0

        goal_low = np.array([0.25, -0.10, 0.040])
        goal_high = np.array([0.35, 0.10, 0.380])

        self.goal = self.np_random.uniform(
            low=goal_low,
            high=goal_high,
        ).astype(np.float32)

        self.model.site("goal").pos[:] = self.goal
        self.model.site("goal").size[0] = self.distance_threshold

        q_init = self._sample_joints()
        self._set_joints(q_init)

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def _get_reward(self, distance: float) -> float:
        k = 100

        reward_linear = -distance
        reward_exp = np.exp(-k * distance) - 1

        reward = reward_exp + reward_linear
        return reward

    def step(self, action):

        ctrl = self._action_to_ctrl(action)

        self._set_joints(ctrl)

        mujoco.mj_forward(self.model, self.data)
        obs = self._get_obs()
        self.step_count += 1

        # reward design
        tcp = self.data.site("tcp").xpos
        distance = np.linalg.norm(self.goal - tcp)
        reward = self._get_reward(distance)

        in_range = bool(distance < self.distance_threshold)

        terminated = in_range and self.terminate_on_success
        truncated = bool(self.step_count >= self.max_episode_steps)

        info = {
            "distance": distance,
            "is_success": in_range,
        }

        return obs, reward, terminated, truncated, info


if __name__ == "__main__":
    env = BlockedRobotEnv()

    obs, info = env.reset()
    action = np.array([1, -1, 0.5, 0])

    joints = env._get_joints()
    ctrl = env._action_to_ctrl(action)

    print("Joints:", np.rad2deg(joints))
    print("Ctrl:", np.rad2deg(ctrl))

    env.close()
