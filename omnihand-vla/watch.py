"""实时观看：Fast-JEPA 选动作 + 近场 VLA 执行（含接触点）。

在桌面 cv2 窗口循环展示：每个场景由 Fast-JEPA 对 front/middle/near 排序，
取 top-1 动作执行并渲染。单筷(d=1)/双筷(d=2)交替。
"""
import json
import os
import sys

import cv2

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import sim  # noqa: E402
from fast_jepa_predictor import FastJEPAPredictor  # noqa: E402
from display import Display  # noqa: E402  (jepa-v11 渲染基础设施)

WIN = "OmniHand 3 | Fast-JEPA + VLA | Q to close"


def main():
    jepa = FastJEPAPredictor()
    with open(config.POLICY_PATH) as f:
        policy = json.load(f)
    candidates = [{"name": n, "v": policy[n]} for n in ("front", "middle", "near")]
    displays = {d: Display(d) for d in (1, 2)}

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1440, 1008)

    k = 0
    try:
        while True:
            d = 1 if (k // 2) % 2 == 0 else 2
            case = sim.make_case(94600, k % 12, d=d)
            obs = sim.scene_features(case)
            ranked = jepa.rank(obs, candidates)
            top = ranked[0]
            order = " > ".join(f"{a['name']}:{s:.2f}" for s, a, _ in ranked)
            print(f"scene {k} d={d}  JEPA rank: {order}  -> 执行 {top[1]['name']}", flush=True)
            displays[d].caption = f"{'single' if d==1 else 'double'} chopstick | JEPA picks {top[1]['name']}"
            r = displays[d].play(k, case, top[1]["name"], top[1]["v"])
            print("   result:", r["reason"], "passed", r["passed"], flush=True)
            k += 1
            if cv2.waitKey(1) in (27, 113):
                break
    finally:
        for dd in displays.values():
            dd.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
