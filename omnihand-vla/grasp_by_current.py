"""按电流阈值触发停止的抓盒测试：定位到接触点但不让电流飙升导致 USB 掉线。

序列：OPEN → 慢速闭合（每步看 5 指触觉 + 10 路电流；触觉>0 或 电流>阈值 即停）
      → 保持 3s（每 0.5s 读触觉/电流）→ 慢速张开放下。
"""
import json
import sys
import time

import numpy as np

import real_hand
from map_sim_to_real import sim_closed_target

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
CURRENT_STOP = 200        # mA，单路电流到这儿就停止闭合
HOLD_S = 3.0


def main():
    hand = real_hand.connect()
    real_hand.move_to(hand, OPEN, verbose=False)
    print("OPEN 完成, 触觉:", [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()], flush=True)

    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])
    start = real_hand.read(hand)
    steps = 80
    stopped = None
    for i in range(1, steps + 1):
        cmd = start + (closed - start) * i / steps
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.15)
        tactile = [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()]
        cur = list(hand.get_all_current_reports())
        ang = real_hand.read(hand)
        peak = max(cur) if cur else 0
        print(f"{i:2d}/80 tactile={tactile} cur_peak={peak} pip={ang[4]:.3f}", flush=True)
        if sum(tactile[:5]) > 0 or peak >= CURRENT_STOP:
            stopped = i
            print(f"STOP 于 step {i} (触觉和={sum(tactile[:5])}, 电流峰值={peak})", flush=True)
            break

    if stopped is None:
        print("⚠️ 未触发停止（未接触）", flush=True)

    print(f"保持 {HOLD_S}s...", flush=True)
    t0 = time.time()
    while time.time() - t0 < HOLD_S:
        time.sleep(0.5)
        try:
            tactile = [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()]
            cur = list(hand.get_all_current_reports())
            print(f"  +{time.time()-t0:.1f}s tactile={tactile} cur_peak={max(cur) if cur else 0}", flush=True)
        except Exception as e:
            print(f"  +{time.time()-t0:.1f}s EXC {type(e).__name__}: {e}", flush=True)
            break

    print("慢速张开放下...", flush=True)
    try:
        real_hand.move_to(hand, OPEN, verbose=False)
        print("放下完成", flush=True)
    except Exception as e:
        print("张开 EXC:", type(e).__name__, e, flush=True)


if __name__ == "__main__":
    main()
