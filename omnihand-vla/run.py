"""端到端 demo：在 MuJoCo 里跑双专家（通用模型 + Fast-JEPA 预测器 + 近场 VLA）。

对多个物体类型（单筷 d=1、双筷 d=2）的新场景，用协调器跑抓放，对比
「JEPA top-1 单次」与「协调器（含局部重试/重规划）」的成功率。
"""
import argparse

import sim
from coordinator import Coordinator

OBJECTS = [(1, "单筷 single chopstick"), (2, "双筷 two chopsticks")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=94600)
    ap.add_argument("--trace", type=int, default=-1, help="打印第 N 个场景的状态轨迹")
    args = ap.parse_args()

    coord = Coordinator()
    task = {"object": "chopsticks", "target": "green tray"}

    for d, label in OBJECTS:
        first_hit = coord_hit = 0
        for k in range(args.scenes):
            case = sim.make_case(args.seed, k, d=d)
            res = coord.run_task(task, case)
            if res["success"]:
                coord_hit += 1
            first = res["trace"][2]
            if first[0] == "FINE_CONTACT" and first[1].get("carried") and first[1].get("placed"):
                first_hit += 1
            if k == args.trace:
                print(f"--- {label} scene {k} trace ---")
                for s, dd in res["trace"]:
                    print("  ", s, dd)
        print(f"[{label}] 协调器成功 {coord_hit}/{args.scenes} "
              f"({coord_hit/args.scenes*100:.0f}%)   JEPA top-1 单次 {first_hit}/{args.scenes}")


if __name__ == "__main__":
    main()
