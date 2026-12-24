"""采集多物体类型数据：13 种物体 × 6 场景 × 10 个库动作。

输出 multi.jsonl；训练/未见物体划分见 multi.py 的 TRAIN_OBJ/TEST_OBJ。
"""
import json
import os
import sys

import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import multiprocessing as mp
from side_grasp import cases        # noqa: E402
from multi import MultiWrist, OBJ_IDS, D  # noqa: E402

GAINS = [1.0, 1.0, 12.0]
SCENES = 6
_cache = None


def run_keep(job):
    global _cache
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
    r = env.run7(case, j, None)
    r["obj"] = obj
    r["j"] = j
    for k in ("feedback", "joints", "params"):
        r.pop(k, None)
    return r


def main():
    jobs = []
    for obj in OBJ_IDS:
        for k, (i, spawn, goal) in enumerate(cases(81000 + obj, [obj], SCENES)):
            mass = [55, 95, 125][k % 3]
            mu = [0.5, 0.85, 1.1][k % 3]
            case = (i, spawn, goal, D, mass, mu)
            for j in range(10):
                jobs.append((case, j))
    out = os.path.join(config.ROOT, "multi.jsonl")
    with open(out, "w") as f:
        with mp.get_context("spawn").Pool(8) as pool:
            for n, r in enumerate(pool.imap(run_keep, jobs), 1):
                print(json.dumps(r), file=f, flush=True)
                if n % 40 == 0:
                    print("collected", n, "/", len(jobs), flush=True)
    print("done", out, "rows", len(jobs), flush=True)


if __name__ == "__main__":
    main()
