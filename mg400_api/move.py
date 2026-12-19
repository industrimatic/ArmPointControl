from mg400_api.MG400 import MG400_api

arm = MG400_api()

arm.enable()

arm.move_by_angles(-30, 0, 0, 0)

arm.close()
