"""sim-to-real 干跑：真实 335L RGB-D → 检测物体/标记 → 估尺寸 → Fast-JEPA 选动作。

只做视觉 + 规划 + 显示，不驱动 X2 / OmniHand（无任何执行器指令）。

流程：
  1. 抓真实 RGB + 深度。
  2. 检测橙色物体与蓝色放置标记（与仿真同阈值）。
  3. 由像素面积 + 深度估计物体直径（mm）。
  4. 把 (直径, 名义位置) 作为观测，交给 Fast-JEPA（圆柱世界模型）对 10 个库动作排序。
  5. 打印建议抓法并保存标注图。
"""
import os
import sys

import cv2
import numpy as np
import torch as t

import config
from gemini_cam import capture_rgbd, detect

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402

sys.path.insert(0, config.SIM_DIR)
sys.path.insert(0, config.OMNIHAND_DIR)
from wrist import library  # noqa: E402

LATENT, ACTION, RISK = 32, 13, 3
NOMINAL_FOCAL = 640.0     # 兜底焦距（像素），优先用 SDK 内参


def estimate_object(rgb, depth, ox, oy):
    """由橙色像素 + 深度估计物体直径(mm)与相机系 3D 位置。"""
    if len(ox) < 12:
        return None, None
    cx, cy = int(ox.mean()), int(oy.mean())
    h, w = depth.shape
    # 深度与彩色分辨率不同，按比例映射
    dx, dy = int(cx * w / rgb.shape[1]), int(cy * h / rgb.shape[0])
    z = float(depth[dy, dx]) if depth[dy, dx] > 0 else 1500.0
    focal = NOMINAL_FOCAL
    radius_px = np.sqrt(len(ox) / np.pi) * (w / rgb.shape[1])   # 换算到深度图分辨率
    diameter_mm = 2 * radius_px * z / focal
    # 相机系 3D：以彩色主点为中心的 pinhole（近似，未标定）
    px = (cx - rgb.shape[1] / 2) * z / focal
    py = (cy - rgb.shape[0] / 2) * z / focal
    return diameter_mm, (px, py, z)


def main():
    net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
    ck = t.load(os.path.join(config.ROOT, "gen_jepa.pt"), weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()

    rgb, depth = capture_rgbd()
    (bx, by), (ox, oy) = detect(rgb)
    diam, pos3d = estimate_object(rgb, depth, ox, oy)

    print("=" * 60)
    if diam is None:
        print("未检测到橙色物体，无法估计尺寸。请把橙色物体放入视野。")
        return 1
    print(f"橙色物体: 直径约 {diam:.0f} mm   相机系位置 {pos3d[0]:.0f},{pos3d[1]:.0f},{pos3d[2]:.0f} mm")
    if len(bx) >= 12:
        print(f"蓝色放置标记: 像素 ({int(bx.mean())},{int(by.mean())})")

    # 观测向量（与圆柱世界模型一致）：[d, spawn_x, spawn_y, target_x, target_y, mu, mass]
    obs = np.array([diam, 0.0, 0.0, 0.02, 0.12, 0.85, 55.0], np.float32)
    Z, U = [], []
    for j in range(10):
        z = np.zeros(LATENT, np.float32)
        z[:7] = obs
        oh = np.zeros(10, np.float32)
        oh[j] = 1.0
        uu = np.repeat(oh[None, :], 3, 0)
        uu = np.concatenate([uu, np.eye(3, dtype=np.float32)], 1)
        Z.append(z)
        U.append(uu)
    with t.no_grad():
        p = net(t.tensor(np.array(Z)), t.tensor(np.array(U)))[:, -1, :RISK]
    scores = [float(p[i, 0].sigmoid() - 0.6 * p[i, 1].sigmoid()) for i in range(10)]
    j_best = int(np.argmax(scores))
    plan = library()[j_best]
    print(f"Fast-JEPA 排序: {[round(s,2) for s in scores]}")
    print(f">>> 建议抓法 #{j_best}  (yaw {plan[10]:.0f}°, tilt {plan[11]:.0f}°, roll {plan[12]:.0f}°)")
    print("（干跑：以上为规划结果，未向机器人发送任何执行器指令）")
    print("=" * 60)

    vis = rgb.copy()
    if diam is not None:
        cv2.drawMarker(vis, (int(ox.mean()), int(oy.mean())), (40, 40, 255), cv2.MARKER_CROSS, 28, 2)
        cv2.putText(vis, f"object ~{diam:.0f}mm -> grasp #{j_best}", (int(ox.mean())+20, int(oy.mean())), 0, .7, (40,40,255), 2)
    if len(bx) >= 12:
        cv2.drawMarker(vis, (int(bx.mean()), int(by.mean())), (80, 255, 60), cv2.MARKER_CROSS, 28, 2)
    cv2.imwrite(os.path.join(config.ROOT, "dry_run.png"), vis)
    print("已存 dry_run.png（含检测与建议抓法标注）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
