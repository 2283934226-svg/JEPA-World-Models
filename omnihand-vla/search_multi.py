"""给每种物体搜索专属候选动作（纯 CPU 仿真），输出 multi_library.npy [13, K, 21]。

对每个物体：先评估 10 个全局库动作，再在其周围随机扰动寻找新动作，
最后按「场景覆盖率」贪心选出 K 个候选（让每个场景都尽量有能通过的动作）。
"""
import os
import sys

import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

from multi import MultiWrist, run_action, OBJ_IDS, NAMES, D  # noqa: E402
from wrist import library                                     # noqa: E402
from side_grasp import cases                                 # noqa: E402

K = 4
V = 3
GAINS = [1.0, 1.0, 12.0]
rng = np.random.default_rng(20261224)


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
    print(f"{NAMES[obj]}: coverage {covs}  (V={V})", flush=True)
    return obj, np.array([c[0] for c in chosen[:K]])


def main():
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(8) as pool:
        results = dict(pool.map(search_object, OBJ_IDS))
    arr = np.stack([results[o] for o in OBJ_IDS])          # [13, K, 21]
    np.save(os.path.join(config.ROOT, "multi_library.npy"), arr)
    print("saved multi_library.npy", arr.shape, flush=True)


if __name__ == "__main__":
    main()
