"""更紧握持 v4：在安全点停住后，做小步「微挤」增加夹持力（电流不过 350mA）。

流程：OPEN → 慢速闭合到峰值>=230mA 停 → 记录位置
      → 微挤（沿闭合方向每步 +1/80，逐小步加，峰值>=350 停）
      → 保持 3s → 慢速张开放下。
"""
import json
import time

import numpy as np

import real_hand
from map_sim_to_real import sim_closed_target

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
STOP_MAIN = 230
STOP_SQUEEZE = 350
HOLD_S = 3.0


def main():
    hand = real_hand.connect()
    real_hand.move_to(hand, OPEN, verbose=False)
    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])
    start = real_hand.read(hand)
    steps = 80

    def close_to(i):
        cmd = start + (closed - start) * i / steps
        hand.set_all_active_joint_angles(cmd.tolist())

    # 主闭合：到峰值 230 停
    idx = None
    for i in range(1, steps + 1):
        close_to(i)
        time.sleep(0.15)
        cur = list(hand.get_all_current_reports())
        peak = max(cur) if cur else 0
        ang = real_hand.read(hand)
        if i % 8 == 0 or peak >= 200:
            print(f"close {i:2d}/80 peak={peak} pip={ang[4]:.3f}", flush=True)
        if peak >= STOP_MAIN:
            idx = i
            print(f"主闭合停在 step {i} peak={peak} pip={ang[4]:.3f}", flush=True)
            break
    if idx is None:
        idx = steps
        print("未到阈值，闭合到满", flush=True)

    # 微挤：每次再多 1 步，等电流稳定再看
    for j in range(1, 7):
        i = idx + j
        if i > steps:
            break
        close_to(i)
        time.sleep(0.5)
        cur = list(hand.get_all_current_reports())
        peak = max(cur) if cur else 0
        ang = real_hand.read(hand)
        print(f"squeeze +{j} (step {i}) peak={peak} pip={ang[4]:.3f}", flush=True)
        if peak >= STOP_SQUEEZE:
            print("微挤到上限，停", flush=True)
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
