"""为「NN→JEPA 打分」采集数据：32 物体 × 库中 4 个候选 × 6 个新场景（seed 84000+obj）。

输出 nnjepa_train.jsonl。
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

import multiprocessing as mp
from side_grasp import cases                    # noqa: E402
from multi import MultiWrist, run_action, D     # noqa: E402

K = 4
SCENES = 6
GAINS = [1.0, 1.0, 12.0]
LIB = None
_cache = None


def run_keep(job):
    global LIB, _cache
    if LIB is None:
        LIB = np.load(os.path.join(config.ROOT, "lib_library.npy"))
    case, j = job
    obj = case[0]
    if _cache is None or _cache.obj != obj:
        if _cache is not None:
            _cache.camera.close()
        _cache = MultiWrist(obj)
    env = _cache
    env.gains = GAINS
    env.shift = np.zeros(3)
    env.v = np.zeros(18)
    r = run_action(env, case, LIB[obj - 1][j])
    r["obj"] = obj
    r["j"] = j
    for k in ("feedback", "joints", "params"):
        r.pop(k, None)
    return r


def main():
    jobs = []
    for obj in LO.LIB_IDS:
        for k, (i, spawn, goal) in enumerate(cases(84000 + obj, [obj], SCENES)):
            mass = [55, 95, 125][k % 3]
            mu = [0.5, 0.85, 1.1][k % 3]
            case = (i, spawn, goal, D, mass, mu)
            for j in range(K):
                jobs.append((case, j))
    out = os.path.join(config.ROOT, "nnjepa_train.jsonl")
    with open(out, "w") as f:
        with mp.get_context("spawn").Pool(8) as pool:
            for n, r in enumerate(pool.imap(run_keep, jobs), 1):
                print(json.dumps(r), file=f, flush=True)
                if n % 40 == 0:
                    print("collected", n, "/", len(jobs), flush=True)
    print("done", out, "rows", len(jobs), flush=True)


if __name__ == "__main__":
    main()
