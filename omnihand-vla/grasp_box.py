"""真手抓扑克牌盒测试：触觉监测的慢速闭合 → 保持 → 张开（放下）。

只用手（RS485），不动机械臂。闭合过程中每步读 5 指触觉总和，检测到接触
（超过阈值）就停在当前角度并保持，避免硬压盒子。
"""
import time

import numpy as np

import real_hand
from map_sim_to_real import sim_closed_target
import json

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])


def tactile_sums(hand):
    data = hand.get_all_tactile_sensor_data()
    return [int(np.sum(s.data)) for s in data]


def main():
    hand = real_hand.connect()
    print("起始关节:", np.round(real_hand.read(hand), 3).tolist())
    print("起始触觉:", tactile_sums(hand))

    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])

    start = real_hand.read(hand)
    # 慢速闭合，触觉触发停止
    steps = 40
    stop_idx = None
    for i in range(1, steps + 1):
        cmd = start + (closed - start) * i / steps
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.12)
        t = tactile_sums(hand)
        fingers = sum(t[:5])
        if i % 4 == 0 or fingers > 0:
            print(f"  step {i:2d} 触觉={t} 手指和={fingers}")
        if fingers > 0 and stop_idx is None:
            stop_idx = i
            break
    final = real_hand.read(hand)
    print(f"闭合停止于 step {stop_idx}/{steps}, 触觉={tactile_sums(hand)}")
    print("保持 1.5s...")
    time.sleep(1.5)
    print("保持后触觉:", tactile_sums(hand))

    print("张开（放下）...")
    real_hand.move_to(hand, OPEN)
    time.sleep(0.5)
    print("张开后关节:", np.round(real_hand.read(hand), 3).tolist())
    print("张开后触觉:", tactile_sums(hand))


if __name__ == "__main__":
    main()
