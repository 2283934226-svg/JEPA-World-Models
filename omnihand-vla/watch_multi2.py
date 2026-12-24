"""实时观看 per-object 候选库：Fast-JEPA 给每种物体的 K=4 候选选动作并执行。"""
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
from dual_rgb import NAMES    # noqa: E402
from export_wide import Recorder  # noqa: E402
from multi import MultiWrist, run_action, z_from_case, OBJ_IDS, TRAIN_OBJ, D  # noqa: E402

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402

WIN = "OmniHand 3 | per-object candidates | Q to close"
LATENT, K, RISK = 32, 4, 3
ACTION = K + 3


def scene(obj, seed, k):
    i, spawn, goal = cases(seed, [obj], 1)[0]
    return (i, spawn, goal, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])


class MultiDisplay(MultiWrist, Recorder):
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
        cv2.putText(frame, f'{self.caption}  |  {NAMES[self.obj]}   {g} g   mu {mu:.2f}',
                    (12, 31), 0, .59, (97, 242, 205), 1, cv2.LINE_AA)
        cv2.putText(frame, f'Fast-JEPA picks candidate #{self.pick_j}   |   Q closes viewer',
                    (12, 599), 0, .53, (255, 225, 160), 1, cv2.LINE_AA)
        cv2.imshow(WIN, frame[:, :, ::-1])
        if cv2.waitKey(21) in (27, 113) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit

    def close(self):
        self.camera.close()
        self.render.close()


def main():
    net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
    ck = t.load(os.path.join(config.ROOT, "multi2_jepa.pt"), weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()
    LIB = np.load(os.path.join(config.ROOT, "multi_library.npy"))

    def rank(case):
        Z, U = [], []
        for j in range(K):
            oh = np.zeros(K, np.float32)
            oh[j] = 1.0
            uu = np.repeat(oh[None, :], 3, 0)
            uu = np.concatenate([uu, np.eye(3, dtype=np.float32)], 1)
            Z.append(z_from_case(case))
            U.append(uu)
        with t.no_grad():
            p = net(t.tensor(np.array(Z)), t.tensor(np.array(U)))[:, -1, :RISK]
        return [float(p[i, 0].sigmoid() - 0.6 * p[i, 1].sigmoid()) for i in range(K)]

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1440, 1008)
    displays = {}
    k = 0
    try:
        while True:
            obj = OBJ_IDS[k % len(OBJ_IDS)]
            case = scene(obj, 83000 + obj, k % 9)
            if obj not in displays:
                displays[obj] = MultiDisplay(obj)
            disp = displays[obj]
            scores = rank(case)
            j = int(np.argmax(scores))
            tag = "train" if obj in TRAIN_OBJ else "unseen"
            disp.pick_j = j
            disp.gains = [1.0, 1.0, 12.0]
            disp.shift = np.zeros(3)
            disp.v = np.zeros(18)
            disp.caption = f'{tag} {NAMES[obj]}  score top1={scores[j]:.2f}'
            disp.view.azimuth = [45, 135, 180, 225, 270, 315][k % 6]
            r = run_action(disp, case, LIB[obj - 1][j], disp.caption)
            print(f'[{tag}] {NAMES[obj]} j={j} scores={[round(s,2) for s in scores]} reason={r["reason"]}', flush=True)
            k += 1
    finally:
        for dd in displays.values():
            dd.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
