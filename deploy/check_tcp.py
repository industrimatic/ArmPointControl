from mg400_api.MG400 import MG400_api

arm = MG400_api()

angles = arm.get_angles()[:4]

j1, j2, j3, j4 = angles

pose = arm.get_pos()

fk_pose = arm.dashboard.PositiveSolution(j1, j2, j3, j4, 0, 0)

print("GetPose:", pose)
print("PositiveSolution:", fk_pose)
