"""更紧握持 v3：先提高保护电流阈值(600mA)，再闭合到电流阈值 400mA 停止。

不和 mix_control 混用（文档禁止同时用当前阈值控制与混控）。
"""
import json
import time

import numpy as np

import real_hand
from map_sim_to_real import sim_closed_target

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
CURRENT_STOP = 400
HOLD_S = 3.0


def main():
    hand = real_hand.connect()
    try:
        hand.set_all_current_thresholds([600] * 10)
        print("保护电流阈值已设 600mA", flush=True)
    except Exception as e:
        print("设阈值 err:", e, flush=True)

    real_hand.move_to(hand, OPEN, verbose=False)
    print("OPEN ok", flush=True)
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
            print(f"STOP step {i} peak={peak} tactile_sum={sum(tactile[:5])}", flush=True)
            break

    print(f"保持 {HOLD_S}s ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < HOLD_S:
        time.sleep(0.5)
        try:
            cur = list(hand.get_all_current_reports())
            tactile = [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()]
            print(f"  +{time.time()-t0:.1f}s peak={max(cur) if cur else 0} tactile={tactile}", flush=True)
        except Exception as e:
            print(f"  +{time.time()-t0:.1f}s EXC {type(e).__name__}: {e}", flush=True)
            break

    print("慢速张开...", flush=True)
    try:
        real_hand.move_to(hand, OPEN, verbose=False)
        print("放下完成", flush=True)
    except Exception as e:
        print("张开 EXC:", type(e).__name__, e, flush=True)


if __name__ == "__main__":
    main()
