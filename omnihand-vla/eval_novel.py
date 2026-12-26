"""库外新物体（8 种插值尺寸）评估：NN 几何最近邻 vs Fast-JEPA 排序 vs oracle（自搜）。"""
import json
import os
import sys

import numpy as np
import torch as t

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import novel_objects as NO  # noqa: E402

NO.patch()

import multiprocessing as mp  # noqa: E402
from wrist import library          # noqa: E402
from side_grasp import cases       # noqa: E402
from multi import MultiWrist, run_action, D  # noqa: E402
from nn_grasp import GraspLibrary  # noqa: E402

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402

K = 4
V = 3
GAINS = [1.0, 1.0, 12.0]
LATENT = 32
ACTION = K + 3
RISK = 3
rng = np.random.default_rng(20261225)


def scenes(obj, seed=82000):
    return [(*c, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])
            for k, c in enumerate(cases(seed + obj, [obj], V))]


def zf(obj, spawn, target, mu, mass):
    z = np.zeros(LATENT, np.float32)
    z[:9] = NO.geom_feature(obj)
    z[9], z[10] = spawn
    z[11], z[12] = target
    z[13], z[14] = float(mu), float(mass)
    return z


def uf(j):
    oh = np.zeros(K, np.float32)
    oh[j] = 1.0
    u = np.repeat(oh[None, :], 3, 0)
    return np.concatenate([u, np.eye(3, dtype=np.float32)], 1)


def search_object(obj):
    """给库外物体搜 oracle 候选（搜法同 search_lib）。"""
    env = MultiWrist(obj)
    env.gains = GAINS
    env.shift = np.zeros(3)
    env.v = np.zeros(18)
    sc = scenes(obj, seed=187000)

    def evaluate(a):
        cov, pen, rw = 0, 0, 0.0
        for s, case in enumerate(sc):
            r = run_action(env, case, a)
            if r["passed"]:
                cov |= (1 << s)
            if r["reason"] == "penetration limit":
                pen += 1
            rw += float(r["reward"])
        return cov, pen, rw

    pool = []
    lib = library()
    for j in range(len(lib)):
        cov, pen, rw = evaluate(lib[j])
        pool.append((lib[j].copy(), cov, pen, rw))
    passing = [p for p in pool if p[1] != 0] or pool
    for _ in range(24):
        base = passing[int(rng.integers(len(passing)))][0].copy()
        a = base.copy()
        a[:10] += rng.normal(0, 0.25, 10)
        a[10:13] += rng.normal(0, 12, 3)
        a[13:16] += rng.normal(0, 0.003, 3)  # translation is in metres
        a[17:20] += rng.normal(0, 5, 3)
        a[20] = float(np.clip(a[20] + rng.normal(0, 0.006), 0.0, 0.04))
        cov, pen, rw = evaluate(a)
        pool.append((a, cov, pen, rw))

    chosen, covered = [], 0
    for _ in range(K):
        best, best_score = None, (-1, -1e9)
        for p in pool:
            if any(np.array_equal(p[0], c[0]) for c in chosen):
                continue
            new = p[1] & ~covered
            score = (bin(new).count("1"), -0.4 * p[2] + 0.01 * p[3])
            if score > best_score:
                best, best_score = p, score
        if best is None:
            break
        chosen.append(best)
        covered |= best[1]
    while len(chosen) < K:
        for p in pool:
            if not any(np.array_equal(p[0], c[0]) for c in chosen):
                chosen.append(p)
                break
        else:
            break
    env.camera.close()
    return obj, np.array([c[0] for c in chosen[:K]]), np.array([bin(c[1]).count("1") for c in chosen[:K]], np.int32)


def main():
    with mp.get_context("spawn").Pool(8) as pool:
        res = pool.map(search_object, NO.NOVEL_IDS)
    oracle = {o: (acts, covs) for o, acts, covs in res}
    for o, acts, covs in res:
        print(f"(oracle search) {NO.ALL_NAMES[o]:10s} cov={covs.tolist()}", flush=True)

    net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
    ck = t.load(os.path.join(config.ROOT, "nnjepa.pt"), weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()
    lib = GraspLibrary()

    tot = {k: 0 for k in ("nn_top1", "nn4", "jepa_top1", "jepa_top2", "jepa_all", "oracle_top1", "oracle_all")}
    n_scene = 0
    for obj in NO.NOVEL_IDS:
        env = MultiWrist(obj)
        env.gains = GAINS
        env.shift = np.zeros(3)
        env.v = np.zeros(18)
        feat = NO.geom_feature(obj)
        nn_row = int(lib.nearest(feat, 1)[0])
        acts = lib.actions[nn_row]
        cov_order = np.argsort(-lib.cov[nn_row])
        o_acts, o_covs = oracle[obj]
        o_order = np.argsort(-o_covs)
        res_o = dict(name=NO.ALL_NAMES[obj], nn=lib.names[nn_row],
                     nn_top1=0, nn4=0, jepa_top1=0, jepa_top2=0, jepa_all=0, oracle_top1=0, oracle_all=0)
        for case in scenes(obj):
            i, spawn, goal, d, mass, mu = case
            z = zf(i, spawn, goal, mu, mass)
            zz = t.tensor(np.stack([z] * K))
            uu = t.tensor(np.stack([uf(j) for j in range(K)]))
            with t.no_grad():
                p = net(zz, uu)[:, -1, :RISK]
            scores = np.array([float(p[j, 0].sigmoid() - 0.6 * p[j, 1].sigmoid()) for j in range(K)])
            j_order = np.argsort(-scores)
            n_scene += 1

            def first_pass(order, arr):
                for pos, j in enumerate(order):
                    if run_action(env, case, arr[int(j)])["passed"]:
                        return pos + 1
                return 99

            n4 = first_pass(cov_order, acts)
            nt1 = 1 if n4 == 1 else 0
            j1 = first_pass(j_order, acts)
            o1 = first_pass(o_order, o_acts)
            res_o["nn4"] += int(n4 <= 4)
            res_o["nn_top1"] += nt1
            res_o["jepa_top1"] += int(j1 <= 1)
            res_o["jepa_top2"] += int(j1 <= 2)
            res_o["jepa_all"] += int(j1 <= 4)
            res_o["oracle_all"] += int(o1 <= 4)
            res_o["oracle_top1"] += int(o1 <= 1)
        env.camera.close()
        for k in tot:
            tot[k] += res_o[k]
        print(f"{res_o['name']:10s} NN={res_o['nn']:12s} nn_top1={res_o['nn_top1']} nn4={res_o['nn4']} "
              f"jepa={res_o['jepa_top1']}/{res_o['jepa_top2']}/{res_o['jepa_all']} oracle={res_o['oracle_top1']}/{res_o['oracle_all']}",
              flush=True)

    n = n_scene
    print(f"\nTOTAL ({len(NO.NOVEL_IDS)} novel objects, {n} scenes):", flush=True)
    for k in ("nn_top1", "nn4", "jepa_top1", "jepa_top2", "jepa_all", "oracle_top1", "oracle_all"):
        print(f"  {k:12s} {tot[k]}/{n} = {100*tot[k]/n:.1f}%", flush=True)


if __name__ == "__main__":
    main()
