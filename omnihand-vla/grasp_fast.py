"""快速自动抓取（像人手一样快）：
Fast-JEPA 选抓法 → 从当前姿态 1.2s 快速闭合到目标 → 335L 确认状态
→ 保持 3s → 1.2s 快速张开（放下）。
"""
import os
import sys
import time

import numpy as np
import torch as t

import config
import real_hand

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)
sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from grasp_auto import OPEN, action_closed, LATENT, ACTION, RISK  # noqa: E402
from fast_world_model import FastWorldModel  # noqa: E402
from lock_poker import lock_box, load_template  # noqa: E402
from grasp_watch import Cam  # noqa: E402


def main():
    # --- Fast-JEPA 选动作 ---
    net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
    ck = t.load(os.path.join(config.ROOT, "gen_jepa.pt"), weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()

    # 双模板：立放 + 平放，取匹配得分高的
    import cv2
    tmpl_upright = load_template()
    flat_path = os.path.join(config.ROOT, "box_template_flat.png")
    tmpl_flat = cv2.imread(flat_path) if os.path.exists(flat_path) else None
    templates = [("upright", tmpl_upright)]
    if tmpl_flat is not None:
        templates.append(("flat", tmpl_flat))

    cam = Cam()
    st = None
    used = None
    for _ in range(20):
        rgb, depth = cam.grab(500)
        if rgb is None:
            continue
        best = None
        for name, tmpl in templates:
            s = lock_box(rgb, depth, tmpl)
            if s is not None and (best is None or s["score"] > best[0]["score"]):
                best = (s, name)
        if best is not None:
            st, used = best
            break
    if st is None:
        print("未检测到盒子", flush=True)
        cam.close(); return
    print(f"检测模板: {used}  score={st['score']:.2f}", flush=True)
    tmpl = dict(templates)[used]

    w_mm, h_mm = st["size_mm"]
    d_proxy = 63.0 if used == "flat" else float(np.clip(w_mm, 50, 72))
    x, y, w, h = st["bbox"]
    cx, cy = x + w / 2, y + h / 2
    X = (cx - 640.5) / 611.5 * st["depth_mm"] / 1000.0
    Y = (cy - 363.0) / 611.5 * st["depth_mm"] / 1000.0
    obs = np.array([d_proxy, float(np.clip(X, -.0055, .0055)),
                    float(np.clip(Y, -.0055, .0055)), 0.02, 0.12, 0.85, 55.0], np.float32)
    Z, U = [], []
    for j in range(10):
        z = np.zeros(LATENT, np.float32); z[:7] = obs
        oh = np.zeros(10, np.float32); oh[j] = 1.0
        Z.append(z)
        U.append(np.concatenate([np.repeat(oh[None, :], 3, 0), np.eye(3, dtype=np.float32)], 1))
    with t.no_grad():
        p = net(t.tensor(np.array(Z)), t.tensor(np.array(U)))[:, -1, :RISK]
    scores = [float(p[i, 0].sigmoid() - 0.6 * p[i, 1].sigmoid()) for i in range(10)]
    j_best = int(np.argmax(scores))
    target = action_closed(j_best)
    print(f"盒子 {w_mm:.0f}x{h_mm:.0f}mm d={d_proxy:.0f} → 选抓法 #{j_best}  排序={[round(s,2) for s in scores]}", flush=True)

    # --- 执行 ---
    hand = real_hand.connect()
    hand.set_all_current_thresholds([1000] * 10)
    start = real_hand.read(hand)
    print("起点:", np.round(start, 3).tolist(), flush=True)

    n = 24
    for i in range(1, n + 1):
        cmd = start + (target - start) * i / n
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.05)
    print("快速闭合完成 (1.2s)", flush=True)
    time.sleep(0.3)
    cur = list(hand.get_all_current_reports())
    print("闭合后电流峰值:", max(cur) if cur else 0, flush=True)
    rgb, depth = cam.grab(300)
    st2 = lock_box(rgb, depth, tmpl) if rgb is not None else None
    if st2 is not None:
        print(f"335L: 盒子 cy={st2['bbox'][1]+st2['bbox'][3]/2:.0f} z={st2['depth_mm']:.0f} "
              f"score={st2['score']:.2f}", flush=True)

    print("保持 3s ...", flush=True)
    for k in range(6):
        time.sleep(0.5)
        cur = list(hand.get_all_current_reports())
        print(f"  +{(k+1)*0.5:.1f}s peak={max(cur) if cur else 0}", flush=True)

    n = 24
    for i in range(1, n + 1):
        cmd = target + (OPEN - target) * i / n
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.05)
    cam.close()
    print("快速张开放下完成", flush=True)


if __name__ == "__main__":
    main()
