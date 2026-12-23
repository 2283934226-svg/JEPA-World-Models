"""真手抓扑克牌盒：触觉自适应的「握持-保持-释放」。

序列：
  OPEN → 慢速闭合（每步读触觉，接触即停）→ 微挤 2 步 → 保持 3s（每 0.5s 读触觉）→ 慢速张开放下。

不移动机械臂（未接 X2）。运行前请确保盒子在手指/拇指的抓取空间内。
"""
import time

import numpy as np

import real_hand
from map_sim_to_real import sim_closed_target
import json

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
HOLD_S = 3.0


def tactile_sums(hand):
    return [int(np.sum(s.data)) for s in hand.get_all_tactile_sensor_data()]


def main():
    hand = real_hand.connect()
    print("起始关节:", np.round(real_hand.read(hand), 3).tolist())
    print("起始触觉:", tactile_sums(hand))

    # 确保从 OPEN 开始
    print("\n[1] 张开到 OPEN ...")
    real_hand.move_to(hand, OPEN, verbose=False)

    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])

    print("[2] 慢速闭合（触觉触发停止）...")
    start = real_hand.read(hand)
    steps = 40
    contact_step = None
    for i in range(1, steps + 1):
        cmd = start + (closed - start) * i / steps
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.12)
        t = tactile_sums(hand)
        fingers = sum(t[:5])
        if i % 5 == 0 or fingers > 0:
            print(f"  step {i:2d}/40 触觉={t} 手指和={fingers}")
        if fingers > 0:
            contact_step = i
            break

    if contact_step is None:
        print("  ⚠️ 40 步内未检测到触觉接触（盒子不在指间）")
    else:
        print(f"  接触于 step {contact_step}/40，触觉={tactile_sums(hand)}")
        print("[3] 微挤 2 步 ...")
        for _ in range(2):
            i = min(steps, (contact_step or 0) + 1)
            contact_step += 1
            cmd = start + (closed - start) * contact_step / steps
            hand.set_all_active_joint_angles(cmd.tolist())
            time.sleep(0.15)
            print("  挤后触觉:", tactile_sums(hand))

    print(f"\n[4] 保持 {HOLD_S}s ...")
    t0 = time.time()
    while time.time() - t0 < HOLD_S:
        time.sleep(0.5)
        print(f"  +{time.time()-t0:.1f}s 触觉={tactile_sums(hand)} 关节={np.round(real_hand.read(hand),3).tolist()}")

    print("\n[5] 慢速张开（放下）...")
    real_hand.move_to(hand, OPEN)
    print("放下后触觉:", tactile_sums(hand))


if __name__ == "__main__":
    main()
