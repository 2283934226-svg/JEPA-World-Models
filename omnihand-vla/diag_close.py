"""慢速闭合并记录每步触觉/电流，诊断接触瞬间的 USB 掉线。"""
import time

import numpy as np

import json

import real_hand
from map_sim_to_real import sim_closed_target

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])


def main():
    hand = real_hand.connect()
    real_hand.move_to(hand, OPEN, verbose=False)
    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])
    start = real_hand.read(hand)
    print("start", np.round(start, 3).tolist(), flush=True)
    steps = 80
    for i in range(1, steps + 1):
        cmd = start + (closed - start) * i / steps
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.15)
        try:
            t = [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()]
            cur = list(hand.get_all_current_reports())
            ang = real_hand.read(hand)
            print(f"{i:2d}/80 tactile={t} cur={cur} pip={ang[4]:.3f}", flush=True)
        except Exception as e:
            print(f"{i:2d}/80 EXC {type(e).__name__}: {e}", flush=True)
            break
        if sum(t[:5]) > 0:
            print("CONTACT", flush=True)
            break


if __name__ == "__main__":
    main()
