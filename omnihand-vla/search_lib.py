"""建库：给扩展库的新 19 种物体搜候选抓法，合并旧的 13 种 → lib_library.npy。

输出：
  lib_library.npy  [32, 4, 21]  每种物体 4 个候选动作（行 = obj-1）
  lib_cov.npy      [32, 4]      每个候选在其搜索场景（seed 91000+obj, V=3）上的覆盖数
  lib_meta.json                 物体元数据（name/kind/size/height/kind_idx）
"""
import json
import os
import sys

import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import lib_objects as LO  # noqa: E402

LO.patch()

from multi import MultiWrist, run_action, D  # noqa: E402
from wrist import library                     # noqa: E402
from side_grasp import cases                  # noqa: E402

K = 4
V = 3
GAINS = [1.0, 1.0, 12.0]
rng = np.random.default_rng(20261225)


def scenes(i):
    return [(*c, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])
            for k, c in enumerate(cases(91000 + i, [i], V))]


def search_object(obj):
    env = MultiWrist(obj)
    env.gains = GAINS
    env.shift = np.zeros(3)
    env.v = np.zeros(18)
    sc = scenes(obj)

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
        base = passing[rng.integers(len(passing))][0].copy()
        a = base.copy()
        a[:10] += rng.normal(0, 0.25, 10)
        a[10:13] += rng.normal(0, 12, 3)
        a[13:16] += rng.normal(0, 0.003, 3)  # translation is in metres
        a[17:20] += rng.normal(0, 5, 3)
        a[20] = float(np.clip(a[20] + rng.normal(0, 0.006), 0.0, 0.04))
        cov, pen, rw = evaluate(a)
        pool.append((a, cov, pen, rw))

    chosen = []
    covered = 0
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
    covs = [bin(c[1]).count("1") for c in chosen[:K]]
    print(f"{LO.ALL_NAMES[obj]}: cov={covs}", flush=True)
    return obj, np.array([c[0] for c in chosen[:K]]), np.array(covs, np.int32)


def eval_existing(obj):
    """旧 13 种：在相同 seed 上算候选覆盖。"""
    env = MultiWrist(obj)
    env.gains = GAINS
    env.shift = np.zeros(3)
    env.v = np.zeros(18)
    sc = scenes(obj)
    old = np.load(os.path.join(config.ROOT, "multi_library.npy"))
    acts = old[obj - 1]
    covs = []
    for a in acts:
        cov = 0
        for s, case in enumerate(sc):
            r = run_action(env, case, a)
            if r["passed"]:
                cov |= (1 << s)
        covs.append(bin(cov).count("1"))
    env.camera.close()
    print(f"(old) {LO.ALL_NAMES[obj]}: cov={covs}", flush=True)
    return obj, acts.copy(), np.array(covs, np.int32)


def main():
    import multiprocessing as mp
    old = np.load(os.path.join(config.ROOT, "multi_library.npy"))
    lib = np.zeros((len(LO.LIB_IDS), K, 21), np.float64)
    cov = np.zeros((len(LO.LIB_IDS), K), np.int32)
    for o in range(1, 14):
        lib[o - 1] = old[o - 1]

    with mp.get_context("spawn").Pool(8) as pool:
        res_old = pool.map(eval_existing, list(range(1, 14)))
        for o, acts, covs in res_old:
            cov[o - 1] = covs
        res_new = pool.map(search_object, LO.NEW_IDS)
        for o, acts, covs in res_new:
            lib[o - 1] = acts
            cov[o - 1] = covs

    np.save(os.path.join(config.ROOT, "lib_library.npy"), lib)
    np.save(os.path.join(config.ROOT, "lib_cov.npy"), cov)
    meta = []
    for o in LO.LIB_IDS:
        name, kind, size, height, yaw = LO.ALL_ITEMS[o]
        meta.append(dict(name=name, kind=int(kind), kind_idx=int(LO.KIND2IDX[kind]),
                         size=list(map(float, size)), height=float(height)))
    json.dump(meta, open(os.path.join(config.ROOT, "lib_meta.json"), "w"), ensure_ascii=False, indent=1)
    print("saved lib_library.npy", lib.shape, "lib_cov.npy", cov.shape, "lib_meta.json", len(meta), flush=True)
    print("total coverage:", int((cov > 0).sum()), "/", cov.size, flush=True)


if __name__ == "__main__":
    main()
