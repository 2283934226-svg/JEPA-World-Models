"""更紧的握持：用 mix_control_by_pt（位置 + 电流限值 mA）闭合抓盒。

从 OPEN 平滑到 CLOSED 目标（角度→电机位置换算），电流限值 TORQUE_MA；
电流由固件限在 300mA 内，比之前 224mA 峰值更紧、又低于 509mA 的掉线点。
保持 3s 后慢速张开放下。
"""
import json
import time

import numpy as np

import real_hand
from map_sim_to_real import sim_closed_target

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
TORQUE_MA = 300
HOLD_S = 3.0


def angle_to_pos(angles):
    L = real_hand.SDK_LIMITS
    a = np.clip(np.asarray(angles, float), L[:, 0], L[:, 1])
    return np.round(4096.0 * (L[:, 1] - a) / (L[:, 1] - L[:, 0])).astype(int).tolist()


def main():
    hand = real_hand.connect()
    real_hand.move_to(hand, OPEN, verbose=False)
    print("OPEN ok", flush=True)
    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])

    p_open = np.array(angle_to_pos(OPEN), float)
    p_closed = np.array(angle_to_pos(closed), float)
    print("pos OPEN :", p_open.astype(int).tolist(), flush=True)
    print("pos CLOSED:", p_closed.astype(int).tolist(), flush=True)

    steps = 60
    for i in range(1, steps + 1):
        p = p_open + (p_closed - p_open) * i / steps
        hand.mix_control_by_pt(np.round(p).astype(int).tolist(), [TORQUE_MA] * 10)
        time.sleep(0.15)
        cur = list(hand.get_all_current_reports())
        ang = real_hand.read(hand)
        tactile = [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()]
        peak = max(cur) if cur else 0
        print(f"{i:2d}/60 peak={peak} pip={ang[4]:.3f} tactile={tactile}", flush=True)
        if peak > 450:
            print("电流接近掉线区，停止闭合", flush=True)
            break

    print(f"保持 {HOLD_S}s (torque 限 {TORQUE_MA}mA)...", flush=True)
    t0 = time.time()
    while time.time() - t0 < HOLD_S:
        time.sleep(0.5)
        cur = list(hand.get_all_current_reports())
        tactile = [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()]
        print(f"  +{time.time()-t0:.1f}s peak={max(cur) if cur else 0} tactile={tactile}", flush=True)

    print("慢速张开...", flush=True)
    real_hand.move_to(hand, OPEN, verbose=False)
    print("放下完成", flush=True)


if __name__ == "__main__":
    main()
