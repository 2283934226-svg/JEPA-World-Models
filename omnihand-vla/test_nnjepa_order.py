"""评估「NN 出候选 → Fast-JEPA 排序 → 依次尝试到通过」。

对比两种排序：
  JEPA   : Fast-JEPA 风险头分数从高到低
  cov    : 邻居候选在其搜索场景上的覆盖数从高到低
指标：top1 / top2 / all4 的成功数（96 个全新场景）。
"""
import json
import os
import sys

import numpy as np
import torch as t

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import lib_objects as LO  # noqa: E402

LO.patch()

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402
from multi import MultiWrist, run_action, D  # noqa: E402
from side_grasp import cases                 # noqa: E402
from nn_grasp import GraspLibrary            # noqa: E402

t.set_num_threads(4)
LATENT = 32
K = 4
ACTION = K + 3
RISK = 3
V = 3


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


def evalscenes(o):
    return [(*c, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])
            for k, c in enumerate(cases(82000 + o, [o], V))]


def main():
    net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
    ck = t.load(os.path.join(config.ROOT, "nnjepa.pt"), weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()
    lib = GraspLibrary()
    tot = {k: 0 for k in ("jepa_top1", "jepa_top2", "jepa_all", "cov_top1", "cov_top2", "cov_all")}
    n_scene = 0
    rows = []
    for obj in LO.LIB_IDS:
        env = MultiWrist(obj)
        env.gains = [1.0, 1.0, 12.0]
        env.shift = np.zeros(3)
        env.v = np.zeros(18)
        nn_row = int(lib.nearest(LO.geom_feature(obj), 1, exclude=obj)[0])
        acts = lib.actions[nn_row]
        cov_order = np.argsort(-lib.cov[nn_row])
        res = dict(name=LO.ALL_NAMES[obj], nn=lib.names[nn_row])
        for case in evalscenes(obj):
            i, spawn, goal, d, mass, mu = case
            z = zf(i, spawn, goal, mu, mass)
            zz = t.tensor(np.stack([z] * K))
            uu = t.tensor(np.stack([uf(j) for j in range(K)]))
            with t.no_grad():
                p = net(zz, uu)[:, -1, :RISK]
            scores = np.array([float(p[j, 0].sigmoid() - 0.6 * p[j, 1].sigmoid()) for j in range(K)])
            jeta_order = np.argsort(-scores)
            n_scene += 1

            def first_pass(order):
                for pos, j in enumerate(order):
                    if run_action(env, case, acts[int(j)])["passed"]:
                        return pos + 1
                return 99

            tj = first_pass(jeta_order)
            tc = first_pass(cov_order)
            for pre, tag in ((tj, "jepa"), (tc, "cov")):
                if pre <= 1:
                    tot[f"{tag}_top1"] += 1
                if pre <= 2:
                    tot[f"{tag}_top2"] += 1
                if pre <= 4:
                    tot[f"{tag}_all"] += 1
            res["jepa"] = res.get("jepa", 0) + (1 if tj <= 1 else 0)
            res["cov"] = res.get("cov", 0) + (1 if tc <= 1 else 0)
            # JEPA 与 cov 的排序是否一致
            res["same"] = res.get("same", 0) + int(list(jeta_order) == list(cov_order))
        env.camera.close()
        rows.append(res)
        print(f"{res['name']:16s} NN={res['nn']:14s} jepa_top1={res['jepa']} cov_top1={res['cov']} same_order={res['same']}/3",
              flush=True)

    print(f"\nTOTAL ({n_scene} scenes):", flush=True)
    for k in ("jepa_top1", "jepa_top2", "jepa_all", "cov_top1", "cov_top2", "cov_all"):
        print(f"  {k:10s} {tot[k]}/{n_scene} = {100*tot[k]/n_scene:.1f}%", flush=True)


if __name__ == "__main__":
    main()
