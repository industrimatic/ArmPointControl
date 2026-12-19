"""在 Arm 工程根目录运行 python -m deploy.check_fk [--ip 192.168.1.6]。
默认回放已有的 GetPose 数据。联网时只调用 Dashboard 正解，不使能、不运动。
"""

import argparse
import re

import mujoco
import numpy as np

from blocked_robot_env import BlockedRobotEnv

# 原实验中的三个姿态，单位分别为度、毫米，仅用于核对坐标系与参数。
REFERENCE = [
    ((0, 0, 0, 0), (284.570679, 0, 121.207596)),
    ((0, 10, 0, 0), (314.821503, 0, 118.560997)),
    ((0, 0, 10, 0), (281.910980, 0, 90.806885)),
]

# 仅用于计算的独立测试点，不能作为运动轨迹使用。
TEST = [
    (-5, 15, 5, 0),
    (-10, 5, 25, 0),
    (-15, 25, 10, 0),
    (-20, 10, 35, 0),
    (-25, 30, 30, 0),
    (-15, 35, 20, 15),
    (-15, 35, 20, -15),
]


def controller_xyz(dashboard, angles):
    j1, j2, j3, j4 = angles
    if not -30 <= j1 <= 0:
        raise ValueError("J1 超出本次测试范围")
    # User=0, Tool=0。必须与采集参考数据时的坐标系一致。
    reply = dashboard.PositiveSolution(j1, j2, j3, j4, 0, 0)
    if not isinstance(reply, str):
        raise RuntimeError(f"没有收到有效回复：{reply!r}")
    match = re.fullmatch(
        r"0\s*,\s*\{([^{}]+)\}\s*,\s*PositiveSolution\([^;]*\)\s*;",
        reply.strip(),
    )
    if match is None:
        raise RuntimeError(f"正解失败或回复不完整：{reply!r}")
    values = np.array(match.group(1).split(","), dtype=float)
    if values.size != 4 or not np.isfinite(values).all():
        raise ValueError(f"位姿数据异常：{reply!r}")
    return values[:3]


def compare(env, angles, controller):
    joints = np.deg2rad(angles)
    env._set_joints(joints)
    mujoco.mj_forward(env.model, env.data)
    origin = env.data.site("robot_origin").xpos
    nominal = (env._get_tcp() - origin) * 1000

    # 上次实验反推的等效长度。只对预测位置做修正，不改 XML 或权重。
    j1, j2, j3, _ = joints
    dl2 = 174.20755 - 175.0
    dl3 = 175.07071 - 175.0
    dr = dl2 * np.sin(j2) + dl3 * np.cos(j3)
    dz = dl2 * np.cos(j2) - dl3 * np.sin(j3)
    offset = np.array([dr * np.cos(j1), dr * np.sin(j1), dz])
    corrected = nominal + offset
    before = np.linalg.norm(nominal - controller)
    after = np.linalg.norm(corrected - controller)
    print(f"{str(angles):24s} 原模型 {before:.5f} mm   修正后 {after:.5f} mm")
    return before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", help="指定 MG400 IP 才会连接 29999 端口")
    args = parser.parse_args()
    env = BlockedRobotEnv()
    dashboard = None
    try:
        if args.ip:
            from mg400_api.dobot_api import DobotApiDashboard

            dashboard = DobotApiDashboard(args.ip, 29999)
            dashboard.socket_dobot.settimeout(3.0)

        print("参考点（用于估计连杆参数，不能用于独立验证）")
        for angles, recorded in REFERENCE:
            xyz = np.array(recorded)
            if dashboard is not None:
                xyz = controller_xyz(dashboard, angles)
                diff = np.linalg.norm(xyz - recorded)
                print(f"正解与原 GetPose 的差值 {diff:.5f} mm")
                if diff > 0.1:
                    raise RuntimeError(
                        "参考点差值超过诊断阈值 0.1 mm，请先核对 User、Tool 和数据来源"
                    )
            compare(env, angles, xyz)

        if dashboard is None:
            print("离线回放结束，未连接控制器。")
            return

        print("独立测试点")
        errors = []
        for angles in TEST:
            xyz = controller_xyz(dashboard, angles)
            print("控制器 XYZ (mm):", xyz)
            errors.append(compare(env, angles, xyz))

        for name, column in zip(("原模型", "修正后"), np.array(errors).T):
            print(f"{name} 平均 {column.mean():.5f} mm，最大 {column.max():.5f} mm")
    finally:
        if dashboard is not None:
            dashboard.close()
        env.close()


if __name__ == "__main__":
    main()
