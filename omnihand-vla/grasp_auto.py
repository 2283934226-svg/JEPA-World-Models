"""自动选抓法的真机抓取：
  335L 看盒子（尺寸 + 相对位置）→ Fast-JEPA 对 10 个库动作打分 → 选 top-1
  → 真手闭合（335L 视觉触发 + 电流上限）→ 保持 3s → 放下。
"""
import os
import sys
import time

import cv2
import numpy as np
import torch as t

import config
import real_hand

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)
sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from wrist import library            # noqa: E402
from contact7 import TEST_CLOSED     # noqa: E402
from fast_world_model import FastWorldModel  # noqa: E402

from lock_poker import lock_box, load_template  # noqa: E402
from grasp_watch import Cam                    # noqa: E402

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
LATENT, ACTION, RISK = 32, 13, 3
CURRENT_STOP = 900


def action_closed(j):
    p = library()[j]
    a = np.tanh(p[:10])
    delta = a[:7] * np.array([.016, .014, .019, .55, .60, .44, .48])
    c = TEST_CLOSED.copy()
    c[:3] += delta[3:6]
    c[[4, 5, 7, 9]] += delta[6]
    return np.clip(c, real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])


def main():
    net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
    ck = t.load(os.path.join(config.ROOT, "gen_jepa.pt"), weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()

    tmpl = load_template()
    cam = Cam()
    rgb = depth = None
    st = None
    for _ in range(20):
        rgb, depth = cam.grab(500)
        if rgb is not None:
            st = lock_box(rgb, depth, tmpl)
        if st is not None:
            break
    if st is None:
        print("未检测到盒子", flush=True)
        cam.close()
        return
    w_mm, h_mm = st["size_mm"]
    d_proxy = float(np.clip(w_mm, 50, 72))
    # 相对位置 → spawn（米，裁到仿真训练范围 ±0.0055）
    x, y, w, h = st["bbox"]
    cx, cy = x + w / 2, y + h / 2
    X = (cx - 640.5) / 611.5 * st["depth_mm"] / 1000.0
    Y = (cy - 363.0) / 611.5 * st["depth_mm"] / 1000.0
    spawn_x = float(np.clip(X, -.0055, .0055))
    spawn_y = float(np.clip(Y, -.0055, .0055))
    print(f"盒子: {w_mm:.0f}x{h_mm:.0f}mm 深度 {st['depth_mm']:.0f}mm "
          f"相对位置 ({X*1000:+.1f},{Y*1000:+.1f})mm → d={d_proxy:.0f}", flush=True)

    # Fast-JEPA 打分
    obs = np.array([d_proxy, spawn_x, spawn_y, 0.02, 0.12, 0.85, 55.0], np.float32)
    Z, U = [], []
    for j in range(10):
        z = np.zeros(LATENT, np.float32)
        z[:7] = obs
        oh = np.zeros(10, np.float32)
        oh[j] = 1.0
        Z.append(z)
        U.append(np.concatenate([np.repeat(oh[None, :], 3, 0), np.eye(3, dtype=np.float32)], 1))
    with t.no_grad():
        p = net(t.tensor(np.array(Z)), t.tensor(np.array(U)))[:, -1, :RISK]
    scores = [float(p[i, 0].sigmoid() - 0.6 * p[i, 1].sigmoid()) for i in range(10)]
    j_best = int(np.argmax(scores))
    target = action_closed(j_best)
    print(f"Fast-JEPA 排序: {[round(s,2) for s in scores]}", flush=True)
    print(f"选中抓法 #{j_best}  目标闭合: {np.round(target,3).tolist()}", flush=True)

    # 执行
    hand = real_hand.connect()
    hand.set_all_current_thresholds([1000] * 10)
    real_hand.move_to(hand, OPEN, verbose=False)
    base = st
    start = real_hand.read(hand)
    steps = 200
    moved = False
    for i in range(1, steps + 1):
        cmd = start + (target - start) * i / steps
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.12)
        cur = list(hand.get_all_current_reports())
        peak = max(cur) if cur else 0
        try:
            rgb, depth = cam.grab(200)
            st2 = lock_box(rgb, depth, tmpl) if rgb is not None else None
        except Exception:
            st2 = None
        if st2 is not None:
            dy = base["bbox"][1] + base["bbox"][3] / 2 - (st2["bbox"][1] + st2["bbox"][3] / 2)
            dz = base["depth_mm"] - st2["depth_mm"]
            if abs(dy) > 25 or abs(dz) > 40 or st2["score"] < 0.45:
                print(f"盒子移动/被提起 at step {i} (dy={dy:+.0f} dz={dz:+.0f} score={st2['score']:.2f}) → 停止加力", flush=True)
                moved = True
                break
        if peak >= CURRENT_STOP:
            print(f"电流到上限 at step {i} peak={peak} → 停止", flush=True)
            break
    print(f"保持 3s ... (moved={moved})", flush=True)
    time.sleep(3)
    real_hand.move_to(hand, OPEN, verbose=False)
    cam.close()
    print("放下完成", flush=True)


if __name__ == "__main__":
    main()
