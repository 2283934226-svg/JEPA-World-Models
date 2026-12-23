"""采集带 trace（世界模型状态监督）的训练数据，覆盖多个物体类型（单筷 d=1 + 双筷 d=2）。

直接调用 run7（而非 search.trial），保留 'trace'（Carry/Release 起始的 9 维物体状态）
供 FastWorldModel 世界模型损失使用。
"""
import json
import os
import sys

import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)
from search import Wrist, scene, mp  # noqa: E402

SHIFT = np.array([.0013263, -.0030063, -.0048492])
GAINS = [.6, .45, 6.]
OBJECTS = [1, 2]


def load_candidates():
    with open(config.POLICY_PATH) as f:
        policy = json.load(f)
    return [(name, policy[name]) for name in ("front", "middle", "near")]


def init():
    global tasks
    tasks = {d: Wrist(d) for d in OBJECTS}


def run_keep(job):
    case, v = job
    d = case[3]
    env = tasks[d]
    env.v = np.array(v, dtype=float)
    env.shift = SHIFT
    env.gains = GAINS
    r = env.run7(case, 0, None)
    r["v"] = env.v.tolist()
    r["d"] = d
    return r


def main():
    candidates = load_candidates()
    n_scenes = 30
    seed = 94600
    jobs = []
    for d in OBJECTS:
        for k in range(n_scenes):
            case = scene(seed, k)
            case = (case[0], case[1], case[2], d, case[4], case[5])
            for name, v in candidates:
                jobs.append((case, v))
    out = os.path.join(config.ROOT, "vla_train.jsonl")
    with open(out, "w") as f:
        with mp.get_context("spawn").Pool(8, initializer=init) as pool:
            for n, r in enumerate(pool.imap(run_keep, jobs), 1):
                print(json.dumps(r), file=f, flush=True)
                if n % 24 == 0:
                    print("collected", n, "/", len(jobs), flush=True)
    print("done", out, "rows", len(jobs), flush=True)


if __name__ == "__main__":
    main()
