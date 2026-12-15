import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("./Model/scene.xml")
data = mujoco.MjData(model)


print("nq:", model.nq)
print("nv:", model.nv)
print("nu:", model.nu)
print("njnt:", model.njnt)
print("timestep:", model.opt.timestep)

print("qpos:", data.qpos)
print("qvel:", data.qvel)
print("ctrl:", data.ctrl)

print("goal group:", model.site("goal").group)

mujoco.viewer.launch(model, data)
