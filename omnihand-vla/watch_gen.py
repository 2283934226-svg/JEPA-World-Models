"""实时观看「未见物体泛化」实验：Fast-JEPA 给不同直径圆柱选动作并执行（含接触点）。

训练直径 {50,62,72}，未见直径 {56,68} 循环展示；每个场景用训练好的
Fast-JEPA 对 10 个库动作排序，取 top-1 执行并渲染。
"""
import math
import os
import sys

import cv2
import mujoco as mj
import numpy as np
import torch as t

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)
from side_grasp import cases  # noqa: E402
from wrist import Wrist, library  # noqa: E402
from export_wide import Recorder  # noqa: E402

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402

WIN = "OmniHand 3 | unseen-object generalization | Q to close"
LATENT, ACTION, RISK = 32, 13, 3
TRAIN_D = [50, 62, 72]


def scenes(d, seed, n):
    return [(*c, d, [55, 95, 125][k % 3], [.5, .85, 1.1][(k // 3 + k) % 3])
            for k, c in enumerate(cases(seed, [6], n))]


class GenDisplay(Wrist, Recorder):
    def __init__(self, d):
        Wrist.__init__(self, d)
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
        slip, force, corr, wr, wp = self.meter
        cv2.putText(frame, f'{self.caption}  |  Cylinder {dd} mm   {g} g   mu {mu:.2f}',
                    (12, 31), 0, .59, (97, 242, 205), 1, cv2.LINE_AA)
        cv2.putText(frame, f'Fast-JEPA picks action #{self.pick_j}   |  Q closes viewer',
                    (12, 599), 0, .53, (255, 225, 160), 1, cv2.LINE_AA)
        cv2.imshow(WIN, frame[:, :, ::-1])
        if cv2.waitKey(21) in (27, 113) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit

    def close(self):
        self.camera.close()
        self.render.close()


def main():
    net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
    ck = t.load(os.path.join(config.ROOT, "gen_jepa.pt"), weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()

    def rank(d, case):
        Z, U = [], []
        for j in range(10):
            z = np.zeros(LATENT, np.float32)
            z[:7] = [d, *case[1], *case[2], float(case[5]), float(case[4])]
            oh = np.zeros(10, np.float32)
            oh[j] = 1.0
            uu = np.repeat(oh[None, :], 3, 0)
            uu = np.concatenate([uu, np.eye(3, dtype=np.float32)], 1)
            Z.append(z)
            U.append(uu)
        with t.no_grad():
            p = net(t.tensor(np.array(Z)), t.tensor(np.array(U)))[:, -1, :RISK]
        return [float(p[i, 0].sigmoid() - 0.6 * p[i, 1].sigmoid()) for i in range(10)]

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1440, 1008)
    displays = {}
    k = 0
    try:
        while True:
            d = [50, 56, 62, 68, 72][k % 5]
            case = scenes(d, 83000 + d, 9)[k % 9]
            if d not in displays:
                displays[d] = GenDisplay(d)
            disp = displays[d]
            scores = rank(d, case)
            j = int(np.argmax(scores))
            tag = "unseen" if d not in TRAIN_D else "train"
            disp.pick_j = j
            disp.gains = [1.0, 1.0, 12.0]
            disp.shift = np.zeros(3)
            disp.v = np.zeros(18)
            disp.caption = f'{tag} d={d}mm  JEPA score top1={scores[j]:.2f}'
            disp.view.azimuth = library()[j, 10] + 125
            r = disp.run7(case, j, disp.caption)
            print(f'[{tag}] d={d} j={j} scores={[round(s,2) for s in scores]} reason={r["reason"]}', flush=True)
            k += 1
    finally:
        for dd in displays.values():
            dd.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
