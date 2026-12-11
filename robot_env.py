import gymnasium as gym
import numpy as np
import mujoco


class RobotEnv(gym.Env):
    def __init__(
        self,
        model_path: str = "./Model/scene.xml",
        goal: tuple[float, float, float] = (0.3, 0.1, 0.25),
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
        self.distance_threshold = 0.005
        self.max_episode_steps = 250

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

        joints = np.rad2deg(
            [self.data.joint(name).qpos[0] for name in self.joint_names]
        )
        return joints

    def _get_obs(self):

        arm_angles = np.array(
            [self.data.joint(name).qpos[0] for name in self.joint_names]
        )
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
        action = np.clip(action, -1, 1)

        return self.control_low + (action + 1.0) / 2.0 * (
            self.control_high - self.control_low
        )

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0

        q_init = np.deg2rad([30, 20, 10, 0])
        self._set_joints(q_init)

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def step(self, action):

        ctrl = self._action_to_ctrl(action)
        self.data.ctrl[:] = ctrl

        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)
        obs = self._get_obs()
        self.step_count += 1

        # reward design
        tcp = self.data.site("tcp").xpos
        distance = np.linalg.norm(self.goal - tcp)
        reward = -float(distance)

        terminated = bool(distance < self.distance_threshold)
        truncated = bool(self.step_count >= self.max_episode_steps)

        info = {
            "distance": distance,
            "is_success": terminated,
        }

        return obs, reward, terminated, truncated, info


if __name__ == "__main__":
    env = RobotEnv()

    obs, info = env.reset()
    action = np.zeros(4, dtype=np.float32)

    print(env._get_tcp())

    for i in range(250):

        obs, reward, terminated, truncated, info = env.step(action)
        if i % 10 == 0 or terminated or truncated:

            j1, j2, j3, j4 = env._get_joints()
            print("=" * 20)
            print(
                f"Step: {i + 1:3d} | "
                f"Time: {env.data.time:.3f} | "
                f"Distance: {info['distance']:.4f} | "
                f"Reward: {reward:.4f} | "
                f"Terminated: {terminated} | "
                f"Truncated: {truncated}"
            )
            print(f"Joints: {j1:.2f}, {j2:.2f}, {j3:.2f}, {j4:.2f}, | ")
            print("=" * 20)

        if terminated or truncated:
            break

    env.close()
