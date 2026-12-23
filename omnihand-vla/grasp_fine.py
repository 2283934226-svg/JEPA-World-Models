"""更细步进的更紧握持：160 步、每步 0.25s，电流峰值到 280mA 停，保持 3s 后放下。"""
import json
import time

import numpy as np

import real_hand
from map_sim_to_real import sim_closed_target

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
CURRENT_STOP = 280
HOLD_S = 3.0


def main():
    hand = real_hand.connect()
    real_hand.move_to(hand, OPEN, verbose=False)
    print("OPEN ok", flush=True)
    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])
    start = real_hand.read(hand)
    steps = 160
    stopped = None
    for i in range(1, steps + 1):
        cmd = start + (closed - start) * i / steps
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.25)
        cur = list(hand.get_all_current_reports())
        peak = max(cur) if cur else 0
        ang = real_hand.read(hand)
        tactile = [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()]
        if i % 10 == 0 or peak >= 200 or sum(tactile[:5]) > 0:
            print(f"{i:3d}/160 peak={peak} pip={ang[4]:.3f} tactile={tactile}", flush=True)
        if sum(tactile[:5]) > 0 or peak >= CURRENT_STOP:
            stopped = i
            print(f"STOP step {i} peak={peak} pip={ang[4]:.3f}", flush=True)
            break
    if stopped is None:
        print("未触发停止（可能盒子不在指间）", flush=True)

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
