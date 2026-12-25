"""实时观看「NN 出候选 → Fast-JEPA 打分选 1 个」。

循环 32 种物体：几何最近邻（排除自己）给 4 个候选 → Fast-JEPA 打分 → 选 1 个执行。
Q 关闭窗口。
"""
import os
import sys

import cv2
import mujoco as mj
import numpy as np
import torch as t

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import lib_objects as LO  # noqa: E402

LO.patch()

from side_grasp import cases            # noqa: E402
from export_wide import Recorder        # noqa: E402
from multi import MultiWrist, run_action, D  # noqa: E402
from nn_grasp import GraspLibrary       # noqa: E402

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402

WIN = "OmniHand 3 | NN -> Fast-JEPA pick | Q to close"
LATENT = 32
K = 4
ACTION = K + 3
RISK = 3


def zf(obj, spawn, target, mu, mass):
    z = np.zeros(LATENT, np.float32)
    z[:9] = LO.geom_feature(obj)
    z[9], z[10] = spawn
    z[11], z[12] = target
    z[13], z[14] = float(mu), float(mass)
    return z


def uf(j):
    oh = np.zeros(K, np.float32)
    oh[j] = 1.0
    u = np.repeat(oh[None, :], 3, 0)
    return np.concatenate([u, np.eye(3, dtype=np.float32)], 1)


def scene(obj, seed, k):
    i, spawn, goal = cases(seed, [obj], 1)[0]
    return (i, spawn, goal, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])


class NJDisplay(MultiWrist, Recorder):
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
        cv2.putText(frame, f'JEPA picks candidate #{self.pick_j}   |   Q closes viewer',
                    (12, 599), 0, .53, (255, 225, 160), 1, cv2.LINE_AA)
        cv2.imshow(WIN, frame[:, :, ::-1])
        if cv2.waitKey(21) in (27, 113) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit

    def close(self):
        self.camera.close()
        self.render.close()


def main():
    net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
    ck = t.load(os.path.join(config.ROOT, "nnjepa.pt"), weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()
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
                displays[obj] = NJDisplay(obj)
            disp = displays[obj]
            acts = lib.actions[nn_row]                  # 原始顺序（= 训练时 j 索引）
            case = scene(obj, 83000 + obj, k)
            i, spawn, goal, d, mass, mu = case
            z = zf(i, spawn, goal, mu, mass)
            zz = t.tensor(np.stack([z] * K))
            uu = t.tensor(np.stack([uf(j) for j in range(K)]))
            with t.no_grad():
                p = net(zz, uu)[:, -1, :RISK]
            scores = [float(p[j, 0].sigmoid() - 0.6 * p[j, 1].sigmoid()) for j in range(K)]
            order = np.argsort(-np.array(scores))
            disp.gains = [1.0, 1.0, 12.0]
            disp.shift = np.zeros(3)
            disp.v = np.zeros(18)
            disp.caption = f"NN: {LO.ALL_NAMES[obj]} -> {lib.names[nn_row]}"
            disp.view.azimuth = [45, 135, 180, 225, 270, 315][k % 6]
            tag = "old" if obj <= 13 else "new"
            for rank, j in enumerate(order):
                disp.pick_j = int(j)
                r = run_action(disp, case, acts[int(j)], disp.caption)
                print(f"[{tag}] {LO.ALL_NAMES[obj]} -> NN {lib.names[nn_row]}  JEPA_order={list(map(int, order))} rank={rank} j={int(j)}  {r['reason']} passed={r['passed']}",
                      flush=True)
                if r["passed"]:
                    break
            k += 1
    finally:
        for dd in displays.values():
            dd.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
