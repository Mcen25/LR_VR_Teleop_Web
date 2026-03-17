import argparse
import os
from asyncio import sleep
from pathlib import Path
from typing import Optional

import numpy as np
import pinocchio as pin
from pink import Configuration, solve_ik as pink_solve_ik
from pink.limits import ConfigurationLimit, VelocityLimit
from pink.tasks import FrameTask, PostureTask
from vuer import Vuer, VuerSession
from vuer.schemas import AmbientLight, DirectionalLight, Hands, Movable, PointLight, SceneCamera, Sphere, Urdf

DEFAULT_URDF = Path(__file__).parent.parent / "assets/robots/elrobot/elrobot_follower.urdf"

IK_DT     = 0.05
IK_SOLVER = "quadprog"
EE_FRAME  = "Gripper_Base_v1_1"
ARM_JOINTS = ["rev_motor_01", "rev_motor_02", "rev_motor_03", "rev_motor_04",
              "rev_motor_05", "rev_motor_06", "rev_motor_07"]

VR2ROB = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


def q_to_joint_values(model, q):
    return {j: float(q[model.joints[model.getJointId(j)].idx_q]) for j in ARM_JOINTS}


def vr_mat16_to_se3(mat16) -> pin.SE3:
    m = np.array(mat16, dtype=np.float64).reshape(4, 4, order="F")
    return pin.SE3(VR2ROB @ m[:3, :3], VR2ROB @ m[:3, 3] * 0.5 + np.array([0.0, 0.15, 0.15]))


def build_app(urdf_path: Path, host: str, port: int, cert=None, key=None):
    model = pin.buildModelFromUrdf(str(urdf_path))
    data = model.createData()
    q = pin.neutral(model)
    for jname, angle in [("rev_motor_02", -1.57), ("rev_motor_04", 1.57)]:
        idx = model.joints[model.getJointId(jname)].idx_q
        q[idx] = float(np.clip(angle, model.lowerPositionLimit[idx], model.upperPositionLimit[idx]))
    ik_target: Optional[pin.SE3] = None

    ee_task = FrameTask(EE_FRAME, position_cost=1.0, orientation_cost=0.1)
    posture_task = PostureTask(cost=1e-3)
    limits = [ConfigurationLimit(model), VelocityLimit(model)]

    configuration = Configuration(model, data, q)
    _init_ee_pos = configuration.get_transform_frame_to_world(EE_FRAME).translation.tolist()
    posture_task.set_target_from_configuration(configuration)

    app = Vuer(host=host, port=port, cert=cert, key=key)
    urdf_rel    = str(app.localhost_prefix) + "/" + os.path.relpath(urdf_path, os.getcwd())
    working_rel = str(app.localhost_prefix) + "/" + os.path.relpath(urdf_path.parent, os.getcwd()) + "/"

    @app.add_handler("HAND_MOVE")
    async def hand_move(event, session):
        nonlocal ik_target
        right = (event.value or {}).get("right")
        if right is not None:
            ik_target = vr_mat16_to_se3(right[:16])

    @app.add_handler("OBJECT_MOVE")
    async def object_move(event, session):
        nonlocal ik_target
        pos  = (event.value or {}).get("position")
        quat = (event.value or {}).get("quaternion")
        if pos and quat:
            R = pin.Quaternion(quat[3], quat[0], quat[1], quat[2]).matrix()
            ik_target = pin.SE3(VR2ROB @ R @ VR2ROB.T, VR2ROB @ np.array(pos))

    @app.spawn(start=True)
    async def main(session: VuerSession):
        nonlocal q, ik_target

        session.upsert(Hands(stream=True, key="hands"), to="bgChildren")
        session.upsert @ SceneCamera(key="main-cam", position=[0.5, 0.5, 0.5], lookAt=[0, 0.15, 0.15])
        session.upsert @ AmbientLight(key="ambient", intensity=0.6)
        session.upsert @ DirectionalLight(key="sun", intensity=1.2, position=[1, 2, 1])
        session.upsert @ PointLight(key="fill", intensity=0.8, position=[-0.5, 1, -0.5])
        session.upsert @ Movable(
            Sphere(key="ik-target-mesh", args=[0.02], materialType="standard"),
            key="ik-target", position=_init_ee_pos, showFrame=True,
        )
        session.upsert @ Urdf(
            key="elrobot", src=urdf_rel, workingPath=working_rel,
            position=[0, 0, 0], rotation=[-3.14159/2, 0, 0], scale=1.0,
            jointValues=q_to_joint_values(model, q), parseVisual=True, parseCollision=False,
        )
        print("[teleop] Robot loaded.")

        while True:
            if ik_target is not None:
                try:
                    ee_task.set_target(ik_target)
                    velocity = pink_solve_ik(
                        Configuration(model, data, q), [ee_task, posture_task],
                        IK_DT, solver=IK_SOLVER, limits=limits,
                    )
                    q = pin.integrate(model, q, velocity * IK_DT)
                    session.upsert @ Urdf(
                        key="elrobot", src=urdf_rel, workingPath=working_rel,
                        position=[0, 0, 0], scale=1.0,
                        jointValues=q_to_joint_values(model, q), parseVisual=True, parseCollision=False,
                    )
                except Exception as e:
                    print(f"[teleop] IK error: {e}")
            await sleep(IK_DT)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", default=str(DEFAULT_URDF))
    parser.add_argument("--vuer-port", type=int, default=8012, dest="vuer_port")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--cert", default=None)
    parser.add_argument("--key", default=None)
    args = parser.parse_args()
    build_app(Path(args.urdf), args.host, args.vuer_port, args.cert, args.key).run()
