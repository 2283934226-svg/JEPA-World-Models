"""真手 OmniHand 3 控制模块（RS485）。

提供：连接、读取关节角、限位裁剪、限速斜坡移动到目标姿态。
安全默认：目标自动裁剪到 SDK 限位；按 SDK 速度限位做斜坡；每步 sleep。
"""
import time

import numpy as np

SDK_LIMITS = np.array([
    [-0.03, 1.12], [-1.64, 0.05], [0.0, 0.841], [-0.16, 0.0], [0.0, 1.48353],
    [0.0, 1.48353], [0.0, 0.1693], [0.0, 1.48353], [0.0, 0.185], [0.0, 1.48353]])
SDK_VEL = np.array([0.164, 0.164, 0.308, 0.164, 0.308, 0.308, 0.164, 0.308, 0.164, 0.308])
NAMES = ["thumb_roll", "thumb_abad", "thumb_mcp", "index_abad", "index_pip",
         "middle_pip", "ring_abad", "ring_pip", "pinky_abad", "pinky_pip"]


def connect(port="/dev/ttyACM0", baud=460800, device_id=1, hand="right"):
    from omnihand import OmniHand2025, HandType
    ht = HandType.RIGHT if hand.lower() == "right" else HandType.LEFT
    hand_obj = OmniHand2025.create_hand_by_rs485(ht, device_id, port, baud)
    hand_obj.init()
    time.sleep(0.5)
    return hand_obj


def read(hand):
    return np.array(hand.get_all_active_joint_angles())


def move_to(hand, target, dt=0.1, margin=1.2, verbose=True):
    """按 SDK 速度限位做斜坡移动到 target（自动裁剪到限位）。"""
    target = np.clip(np.asarray(target, float), SDK_LIMITS[:, 0], SDK_LIMITS[:, 1])
    start = read(hand)
    delta = target - start
    duration = float(np.max(np.abs(delta) / (SDK_VEL * margin))) if np.any(delta) else 0.0
    steps = max(1, int(np.ceil(duration / dt)))
    if verbose:
        print(f"move_to: {duration:.2f}s 斜坡, {steps} 步, 最大转动 {np.abs(delta).max():.3f} rad")
    for i in range(1, steps + 1):
        alpha = i / steps
        cmd = start + alpha * delta
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(dt)
    time.sleep(0.5)
    final = read(hand)
    if verbose:
        print("  目标:", np.round(target, 3).tolist())
        print("  读回:", np.round(final, 3).tolist())
        print("  最大偏差:", round(float(np.abs(final - target).max()), 3), "rad")
    return final


if __name__ == "__main__":
    print("真手模块：import real_hand")
