"""再试一次：用更深闭合的 front 抓取配置（PIP 1.267），快速闭合-保持-快速张开。"""
import json
import os
import sys
import time

import cv2
import numpy as np

import config
import real_hand

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)
from grasp_watch import Cam  # noqa: E402
from lock_poker import lock_box, load_template  # noqa: E402
from map_sim_to_real import sim_closed_target  # noqa: E402

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])


def main():
    policy = json.load(open("../jepa-v11/policy.json"))
    target = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])
    print("front 目标:", np.round(target, 3).tolist(), flush=True)

    flat = os.path.join(config.ROOT, "box_template_flat.png")
    tmpl_flat = cv2.imread(flat) if os.path.exists(flat) else None
    tmpl_up = load_template()
    templates = [("upright", tmpl_up)] + ([("flat", tmpl_flat)] if tmpl_flat is not None else [])

    cam = Cam()
    base = None
    used = None
    for _ in range(20):
        rgb, depth = cam.grab(500)
        if rgb is None:
            continue
        best = None
        for name, tmpl in templates:
            s = lock_box(rgb, depth, tmpl)
            if s is not None and s["score"] >= 0.6 and (best is None or s["score"] > best[0]["score"]):
                best = (s, name)
        if best is not None:
            base, used = best
            break
    if base is None:
        print("未检测到盒子（可能被手挡住）—— 继续按手在盒子上方执行", flush=True)
    else:
        print(f"335L 基线: {used} score={base['score']:.2f} depth={base['depth_mm']:.0f}mm", flush=True)

    hand = real_hand.connect()
    hand.set_all_current_thresholds([1000] * 10)
    real_hand.move_to(hand, OPEN, dt=0.06, margin=1.5, verbose=False)
    print("已到 OPEN", flush=True)
    start = real_hand.read(hand)
    print("起点:", np.round(start, 3).tolist(), flush=True)

    n = 60
    for i in range(1, n + 1):
        cmd = start + (target - start) * i / n
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.06)
    print("快速闭合完成 (3.6s)", flush=True)
    time.sleep(0.3)
    cur = list(hand.get_all_current_reports())
    print("闭合后电流峰值:", max(cur) if cur else 0, flush=True)
    print("闭合后角度:", np.round(real_hand.read(hand), 3).tolist(), flush=True)

    print("保持 3s ...", flush=True)
    for k in range(6):
        time.sleep(0.5)
        cur = list(hand.get_all_current_reports())
        rgb, depth = cam.grab(120)
        st = None
        if rgb is not None:
            for name, tmpl in templates:
                s = lock_box(rgb, depth, tmpl)
                if s is not None and s["score"] >= 0.6 and (st is None or s["score"] > st["score"]):
                    st = s
        box = f"box score={st['score']:.2f} z={st['depth_mm']:.0f}" if st else "box not visible"
        print(f"  +{(k+1)*0.5:.1f}s peak={max(cur) if cur else 0}  {box}", flush=True)

    n = 60
    for i in range(1, n + 1):
        cmd = target + (OPEN - target) * i / n
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.06)
    cam.close()
    print("快速张开放下完成", flush=True)


if __name__ == "__main__":
    main()
