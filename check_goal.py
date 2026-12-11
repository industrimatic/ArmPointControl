import mujoco
import numpy as np
from robot_env import RobotEnv
from scipy.optimize import minimize, Bounds, LinearConstraint


def objective(q, env: RobotEnv):

    q1, q2, q3 = q[:3]
    q4 = 0.0

    joints = np.array([q1, q2, q3, q4], dtype=np.float64)
    env._set_joints(joints)
    mujoco.mj_forward(env.model, env.data)
    tcp = env.data.site("tcp").xpos.copy()
    error = env.goal - tcp

    distance = np.linalg.norm(error)

    return distance**2


def check_goal(env: RobotEnv, q0: tuple[float, float, float] = (30, 20, 10)):

    lower = env.control_low[:3]
    upper = env.control_high[:3]

    bounds = Bounds(lower, upper)

    A = np.array([[0.0, -1.0, 1.0]])
    elbow_limit = np.deg2rad(60)

    constraint = LinearConstraint(A, -elbow_limit, elbow_limit)
    q_init = np.deg2rad(q0)

    result = minimize(
        fun=objective,
        args=(env,),
        x0=q_init,
        bounds=bounds,
        constraints=constraint,
        method="SLSQP",
        options={
            "maxiter": 200,
            "ftol": 1e-12,
        },
    )

    return result


if __name__ == "__main__":

    env = RobotEnv()
    result = check_goal(env)

    q1, q2, q3 = result.x
    joints = np.array([q1, q2, q3, 0])
    joints_deg = np.rad2deg(joints)

    distance = 1000 * np.sqrt(result.fun)
    threshold = env.distance_threshold * 1000

    print("is success?:", result.success)
    print("is legal?:", distance <= threshold)
    print("joints:", joints_deg)
    print("threshold:", env.distance_threshold * 1000)
    print("distance(mm):", distance)
