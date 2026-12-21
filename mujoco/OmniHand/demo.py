#!/usr/bin/env python3
import argparse
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).parent / "assets" / "MJCF" / "pick_place.xml"
OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
CLOSED = np.array([0.79947764, -0.92765483, 0.46842718, 0.0, 1.24055917,
                   1.24055917, 0.0, 1.24055917, 0.0, 1.24055917])
PICK = np.array([-0.02880553, -0.01089641, 0.14037212])
LIFT = np.array([0.0, 0.0, 0.08])
TRANSFER = np.array([0.0, 0.120, 0.0])
ABOVE_DROP = np.array([0.0, 0.0, 0.014])


def reset(model, data, hand_position, pickup_offset=(0.0, 0.0)):
    mujoco.mj_resetData(model, data)
    for actuator_id, value in enumerate(OPEN):
        joint_id = model.actuator_trnid[actuator_id, 0]
        data.qpos[model.jnt_qposadr[joint_id]] = value
    for joint in ("index", "middle", "ring", "pinky"):
        flexion = OPEN[4]
        data.joint(f"R_{joint}_dip_joint").qpos[:] = np.polynomial.polynomial.polyval(
            flexion, [0.0, 2.192, -1.425, 0.747, -0.167]
        )
    data.joint("part_free").qpos[:2] += pickup_offset
    data.mocap_pos[0] = hand_position
    data.ctrl[:] = OPEN
    mujoco.mj_forward(model, data)


def move(model, data, position, control, steps, inspect=None):
    start_position = data.mocap_pos[0].copy()
    start_control = data.ctrl.copy()
    for step in range(steps):
        progress = (step + 1) / steps
        eased = progress * progress * (3 - 2 * progress)
        data.mocap_pos[0] = start_position + eased * (position - start_position)
        data.ctrl[:] = start_control + eased * (control - start_control)
        mujoco.mj_step(model, data)
        if inspect is not None and inspect(step) is False:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="OmniHand 3 右手抓放演示")
    parser.add_argument("--headless", action="store_true", help="只运行物理仿真")
    args = parser.parse_args()
    from grasp_checked import regression, watch
    if args.headless:
        return 0 if regression() else 1
    watch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
