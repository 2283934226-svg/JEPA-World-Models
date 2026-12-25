"""实时观看最近邻抓法模块：物体 → 几何最近邻 → 复用其候选抓法（含接触点）。

循环 32 种物体；每个物体用 leave-one-out（排除自己）找几何最近邻，按邻居候选的
覆盖数从高到低尝试，成功即停。Q 关闭窗口。
"""
import os
import sys

import cv2
import mujoco as mj
import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import lib_objects as LO  # noqa: E402

LO.patch()

from side_grasp import cases        # noqa: E402
from export_wide import Recorder    # noqa: E402
from multi import MultiWrist, run_action, D  # noqa: E402
from nn_grasp import GraspLibrary   # noqa: E402

WIN = "OmniHand 3 | nearest-neighbour grasp | Q to close"


def scene(obj, seed, k):
    i, spawn, goal = cases(seed, [obj], 1)[0]
    return (i, spawn, goal, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])


class NNDisplay(MultiWrist, Recorder):
    def __init__(self, obj):
        MultiWrist.__init__(self, obj)
        self.window = self
        self.render = mj.Renderer(self.trial.model, height=480, width=640)
        self.view = mj.MjvCamera()
        self.view.lookat[:] = [0, .045, .095]
        self.view.distance = .65
        self.view.elevation = -19
        self.frames = 0

    def write(self, img):
        dd, g, mu = self.conditions
        frame = np.full((672, 960, 3), [15, 27, 43], np.uint8)
        frame[:576] = img
        frame[:48] = [15, 27, 43]
        cv2.putText(frame, f'{self.caption}  |  {LO.ALL_NAMES[self.obj]}   {g} g   mu {mu:.2f}',
                    (12, 31), 0, .59, (97, 242, 205), 1, cv2.LINE_AA)
        cv2.putText(frame, f'candidate #{self.pick_j}   |   Q closes viewer',
                    (12, 599), 0, .53, (255, 225, 160), 1, cv2.LINE_AA)
        cv2.imshow(WIN, frame[:, :, ::-1])
        if cv2.waitKey(21) in (27, 113) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit

    def close(self):
        self.camera.close()
        self.render.close()


def main():
    lib = GraspLibrary()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1440, 1008)
    displays = {}
    k = 0
    try:
        while True:
            obj = LO.LIB_IDS[k % len(LO.LIB_IDS)]
            nn_row = int(lib.nearest(LO.geom_feature(obj), 1, exclude=obj)[0])
            if obj not in displays:
                displays[obj] = NNDisplay(obj)
            disp = displays[obj]
            order = np.argsort(-lib.cov[nn_row])
            acts = [lib.actions[nn_row][int(j)] for j in order]
            case = scene(obj, 83000 + obj, k)
            disp.gains = [1.0, 1.0, 12.0]
            disp.shift = np.zeros(3)
            disp.v = np.zeros(18)
            nn_name = lib.names[nn_row]
            tag = "old" if obj <= 13 else "new"
            print(f"[{tag}] {LO.ALL_NAMES[obj]} -> NN {nn_name} (cov {lib.cov[nn_row].tolist()})", flush=True)
            for j, a in enumerate(acts):
                disp.pick_j = j
                disp.caption = f"NN: {LO.ALL_NAMES[obj]} -> {nn_name}"
                disp.view.azimuth = [45, 135, 180, 225, 270, 315][(k + j) % 6]
                r = run_action(disp, case, a, disp.caption)
                print(f"    cand {j}: {r['reason']} passed={r['passed']}", flush=True)
                if r["passed"]:
                    break
            k += 1
    finally:
        for dd in displays.values():
            dd.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
