"""采集「未见物体泛化」实验数据：多直径圆柱 × 10 个库动作。

复用 V8 的场景设置（直径 d、质量 55/95/125 g、摩擦 0.5/0.85/1.1），
对每个 (直径, 场景) 跑 10 个库动作，记录结果 + trace。
训练直径 {50,62,72}，测试(未见)直径 {56,68} 在 train_gen.py 里划分。
"""
import json
import os
import sys

import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)
from side_grasp import cases  # noqa: E402
from wrist import Wrist, mp  # noqa: E402

DIAMETERS = [50, 56, 62, 68, 72]
GAINS = [1.0, 1.0, 12.0]


def scenes(d, seed, n):
    return [(*c, d, [55, 95, 125][k % 3], [.5, .85, 1.1][(k // 3 + k) % 3])
            for k, c in enumerate(cases(seed, [6], n))]


_cache = None


def run_keep(job):
    global _cache
    case, j = job
    d = case[3]
    if _cache is None or _cache.d != d:
        if _cache is not None:
            _cache.camera.close()
        _cache = Wrist(d)
    env = _cache
    env.gains = GAINS
    env.shift = np.zeros(3)
    env.v = np.zeros(18)     # d>2 时库动作已含手指位，v 置零（run7 需要 self.v 存在）
    r = env.run7(case, j, None)
    r["d"] = d
    r["j"] = j
    for k in ("feedback", "joints", "params"):
        r.pop(k, None)
    return r


def main():
    jobs = []
    for d in DIAMETERS:
        for c in scenes(d, 81000 + d, 8):       # 8 场景/直径
            for j in range(10):                 # 10 库动作
                jobs.append((c, j))
    out = os.path.join(config.ROOT, "gen.jsonl")
    with open(out, "w") as f:
        with mp.get_context("spawn").Pool(8) as pool:
            for n, r in enumerate(pool.imap(run_keep, jobs), 1):
                print(json.dumps(r), file=f, flush=True)
                if n % 40 == 0:
                    print("collected", n, "/", len(jobs), flush=True)
    print("done", out, "rows", len(jobs), flush=True)


if __name__ == "__main__":
    main()
