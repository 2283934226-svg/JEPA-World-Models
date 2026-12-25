"""留一法评估最近邻抓法模块：每个物体都当「没见过的物体」，用几何最近的已知物体候选。

在全新 seed（82000+obj, V=3）上测场景覆盖：
  top1   最近邻的单个最佳候选
  nn4    最近邻的 4 个候选
  k2     前 2 个最近邻的候选（最多 8 个）
  oracle 该物体自己搜的 4 个候选
"""
import os
import sys

import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import lib_objects as LO  # noqa: E402

LO.patch()

from multi import MultiWrist, run_action, D  # noqa: E402
from side_grasp import cases                  # noqa: E402
from nn_grasp import GraspLibrary             # noqa: E402

V = 3
GAINS = [1.0, 1.0, 12.0]


def scenes(o):
    return [(*c, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])
            for k, c in enumerate(cases(82000 + o, [o], V))]


def coverage(env, sc, acts):
    cov = 0
    for s, case in enumerate(sc):
        for a in acts:
            r = run_action(env, case, a)
            if r["passed"]:
                cov |= (1 << s)
                break
    return bin(cov).count("1")


def main():
    lib = GraspLibrary()
    tot = dict(top1=0, nn4=0, k2=0, oracle=0)
    rows = []
    for obj in LO.LIB_IDS:
        env = MultiWrist(obj)
        env.gains = GAINS
        env.shift = np.zeros(3)
        env.v = np.zeros(18)
        sc = scenes(obj)
        feat = LO.geom_feature(obj)
        nn_rows = lib.nearest(feat, 2, exclude=obj)
        r1 = int(nn_rows[0])

        c_top1 = [lib.actions[r1][int(np.argmax(lib.cov[r1]))]]
        c_nn4 = [lib.actions[r1][int(j)] for j in np.argsort(-lib.cov[r1])]
        c_k2 = []
        for r in nn_rows:
            for j in np.argsort(-lib.cov[r]):
                c_k2.append(lib.actions[int(r)][int(j)])
        c_or = [lib.actions[obj - 1][int(j)] for j in np.argsort(-lib.cov[obj - 1])]

        res = dict(
            obj=obj, name=LO.ALL_NAMES[obj], nn=lib.names[r1],
            top1=coverage(env, sc, c_top1),
            nn4=coverage(env, sc, c_nn4),
            k2=coverage(env, sc, c_k2),
            oracle=coverage(env, sc, c_or),
        )
        env.camera.close()
        for k in tot:
            tot[k] += res[k]
        rows.append(res)
        print(f"{res['name']:16s} NN={res['nn']:14s} top1={res['top1']} nn4={res['nn4']} k2={res['k2']} oracle={res['oracle']}",
              flush=True)

    n = len(LO.LIB_IDS)
    print(f"\nTOTAL ({n} objects, {n*V} scenes): top1={tot['top1']}/{n*V} nn4={tot['nn4']}/{n*V} "
          f"k2={tot['k2']}/{n*V} oracle={tot['oracle']}/{n*V}", flush=True)


if __name__ == "__main__":
    main()
