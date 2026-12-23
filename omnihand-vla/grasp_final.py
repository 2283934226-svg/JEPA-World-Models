"""今日最后一次测试：竖放盒子，握持 ~3s 再放下。

加力停止条件：手指电流峰值达到 STOP_MA（约 330mA）即停止继续闭合，
保持 3s 之后慢速张开放下。

依据：
  - 224mA（PIP≈0.847）可夹住盒子、保持 3s 无掉线
  - 334mA（PIP≈0.859）可夹住、保持 3s 无掉线
  - ~480mA 以上手侧 USB 复位
所以取 330mA 作为停止点：够紧、又离掉线区有约 150mA 余量。
"""
import json
import time

import numpy as np

import real_hand
from map_sim_to_real import sim_closed_target

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
STOP_MA = 330
HOLD_S = 3.0


def main():
    hand = real_hand.connect()
    try:
        hand.set_all_current_thresholds([1000] * 10)
    except Exception:
        pass
    real_hand.move_to(hand, OPEN, dt=0.06, margin=1.5, verbose=False)
    print("OPEN ok", flush=True)

    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])
    start = real_hand.read(hand)
    steps = 140
    stopped = None
    for i in range(1, steps + 1):
        cmd = start + (closed - start) * i / steps
        try:
            hand.set_all_active_joint_angles(cmd.tolist())
            time.sleep(0.1)
            cur = list(hand.get_all_current_reports())
            peak = max(cur) if cur else 0
            ang = real_hand.read(hand)
        except Exception as e:
            print(f"USB EXC at step {i}: {type(e).__name__}: {e}", flush=True)
            return
        if i % 10 == 0 or peak >= 250:
            print(f"{i:3d}/140 peak={peak} pip={ang[4]:.3f}", flush=True)
        if peak >= STOP_MA:
            stopped = i
            print(f"停止加力：step {i} 峰值={peak}mA (阈值{STOP_MA}) pip={ang[4]:.3f}", flush=True)
            break
    if stopped is None:
        print("未达到停止阈值（可能盒子不在指间）", flush=True)

    print(f"保持 {HOLD_S}s ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < HOLD_S:
        time.sleep(0.5)
        try:
            cur = list(hand.get_all_current_reports())
            print(f"  +{time.time()-t0:.1f}s peak={max(cur) if cur else 0}", flush=True)
        except Exception as e:
            print(f"  EXC {type(e).__name__}: {e}", flush=True)
            break

    print("慢速张开放下...", flush=True)
    try:
        real_hand.move_to(hand, OPEN, dt=0.06, margin=1.5, verbose=False)
        print("放下完成", flush=True)
    except Exception as e:
        print("张开 EXC:", type(e).__name__, e, flush=True)


if __name__ == "__main__":
    main()
