"""留一法评估几何条件化生成器：每次留一个物体当"没见过的新物体"。

对每个留出物体 o：
  generator：用几何特征生成 K=4 候选
  NN：最近邻物体的 K=4 搜索候选
  oracle：o 自己搜索出的 K=4 候选
在全新 seed 的 3 个场景上分别测"至少一个候选能通过"的场景覆盖数。
"""
import os
import sys

import numpy as np
import torch

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)
from geom import geom_feature, nearest_other  # noqa: E402
from geo_gen import Gen, K, LIB, train  # noqa: E402
from multi import MultiWrist, run_action, OBJ_IDS, NAMES, D  # noqa: E402
from side_grasp import cases  # noqa: E402

EVAL_SCENES = 3
GAINS = [1.0, 1.0, 12.0]


def scenes(o):
    return [(*c, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])
            for k, c in enumerate(cases(82000 + o, [o], EVAL_SCENES))]


def coverage(env, sc, acts):
    cov = 0
    for s, case in enumerate(sc):
        for a in acts:
            r = run_action(env, case, a)
            if r["passed"]:
                cov |= (1 << s)
                break
    return bin(cov).count("1")


def gen_acts(net, o):
    g = torch.tensor(geom_feature(o)[None, :])
    out = []
    with torch.no_grad():
        for k in range(K):
            s = np.zeros(K, np.float32)
            s[k] = 1.0
            a = net(g, torch.tensor(s[None, :])).numpy()[0]
            out.append(a.astype(np.float64))
    return out


def main():
    for o in OBJ_IDS:
        others = [x for x in OBJ_IDS if x != o]
        net, _ = train(others)
        env = MultiWrist(o)
        env.gains = GAINS
        env.shift = np.zeros(3)
        env.v = np.zeros(18)
        sc = scenes(o)
        g_cov = coverage(env, sc, gen_acts(net, o))
        nn = nearest_other(o, OBJ_IDS)
        nn_cov = coverage(env, sc, [LIB[nn - 1][k].astype(np.float64) for k in range(K)])
        or_cov = coverage(env, sc, [LIB[o - 1][k].astype(np.float64) for k in range(K)])
        env.camera.close()
        print(f"{NAMES[o]:18s} gen={g_cov}/{EVAL_SCENES}  NN({NAMES[nn]})={nn_cov}/{EVAL_SCENES}  oracle={or_cov}/{EVAL_SCENES}",
              flush=True)


if __name__ == "__main__":
    main()
