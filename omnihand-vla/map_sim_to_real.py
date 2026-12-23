"""仿真抓取姿态 → 真手 OmniHand 3 关节映射（干跑：只算不发）。

仿真侧：v11 策略（front/middle/near）→ 由 pinch 配置 + v 向量算出 10 路目标关节角。
真机侧：SDK 右手的 10 路关节限位表，以及真手当前读到的姿态。
输出：目标角 / 限位 / 真手当前角 / 所需转动量 / 是否越限 / 预计运动时间。
不发送任何执行器指令。
"""
import json
import os
import sys

import numpy as np

import config

# SDK 右手的 10 路主动关节限位（来自 API_PYTHON_O10.md）
SDK_LIMITS = np.array([
    [-0.03, 1.12],    # R_thumb_roll
    [-1.64, 0.05],    # R_thumb_abad
    [0.0, 0.841],     # R_thumb_mcp
    [-0.16, 0.0],     # R_index_abad
    [0.0, 1.48353],   # R_index_pip
    [0.0, 1.48353],   # R_middle_pip
    [0.0, 0.1693],    # R_ring_abad
    [0.0, 1.48353],   # R_ring_pip
    [0.0, 0.185],     # R_pinky_abad
    [0.0, 1.48353],   # R_pinky_pip
])
# SDK 速度限位 rad/s
SDK_VEL = np.array([0.164, 0.164, 0.308, 0.164, 0.308, 0.308, 0.164, 0.308, 0.164, 0.308])
NAMES = ["thumb_roll", "thumb_abad", "thumb_mcp", "index_abad", "index_pip",
         "middle_pip", "ring_abad", "ring_pip", "pinky_abad", "pinky_pip"]
# 仿真 pinch 配置（来自 training/.../pinch.json 的 [1][1]）
PIN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 270.0, 0.0, 0.0,
                -0.0110693, -0.0009994, -0.0370276, 1.0, 1.1992734, -0.9601706,
                0.6694565, 1.1927761])


def sim_closed_target(v17):
    """复现 wrist.py run7 里 d<=2 的 closed 目标计算。"""
    v = np.asarray(v17, float)
    custom = PIN.copy()
    custom[17:21] += v[6:10]
    closed = np.zeros(10)
    closed[:3] = custom[17:20]
    closed[[4, 5, 7, 9]] = custom[20]
    return closed


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "jepa-v11", "policy.json")) as f:
        policy = json.load(f)
    targets = {name: sim_closed_target(policy[name]) for name in ("front", "middle", "near")}
    # 真手当前姿态（走 SDK，只读）
    current = None
    try:
        from omnihand import OmniHand2025, HandType
        hand = OmniHand2025.create_hand_by_rs485(HandType.RIGHT, 1, "/dev/ttyACM0", 460800)
        hand.init()
        import time
        time.sleep(0.5)
        current = np.array(hand.get_all_active_joint_angles())
    except Exception as e:
        print("[warn] 未读到真手当前姿态（仅做仿真侧检查）:", e)

    print("=" * 78)
    print(f"{'joint':>14} {'limit':>16} | " + " ".join(f"{n:>8}" for n in targets))
    over = False
    for i, name in enumerate(NAMES):
        row = f"{name:>14} [{SDK_LIMITS[i,0]:+.2f},{SDK_LIMITS[i,1]:+.2f}] |"
        row += " ".join(f"{targets[n][i]:8.3f}" for n in targets)
        lo, hi = SDK_LIMITS[i]
        bad = any(not (lo - 1e-6 <= targets[n][i] <= hi + 1e-6) for n in targets)
        over |= bad
        print(row + ("  <-- 越限" if bad else ""))
    print("-" * 78)
    if current is not None:
        print("真手当前姿态:", np.round(current, 3).tolist())
        for name in ("front", "middle", "near"):
            d = np.abs(targets[name] - current)
            t = d / SDK_VEL
            print(f"{name:>7}: 最大转动 {d.max():.3f} rad, 最慢关节需 {t.max():.2f}s "
                  f"(按 SDK 速度限位)")
    print("=" * 78)
    print("越限:", over, "（干跑，未发送任何指令）")


if __name__ == "__main__":
    main()
