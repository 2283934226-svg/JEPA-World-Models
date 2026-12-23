"""通用物体检测：用深度前景分割找视野里的物体（不依赖颜色）。

对每个前景物体报告：像素包围盒、面积、平均颜色、平均深度、物理尺寸估计。
适合锁定任意物体（扑克牌盒等）。
"""
import sys

import cv2
import numpy as np

from gemini_cam import capture_rgbd


def find_objects(rgb, depth, min_area=300, bg_margin_mm=120):
    """返回前景物体列表：每个 dict(bbox, area, mean_rgb, mean_depth_mm, size_mm)。"""
    valid = depth > 0
    if valid.sum() < 1000:
        return []
    # 背景深度 = 四周边框像素的中位数
    h, w = depth.shape
    border = np.concatenate([depth[0], depth[-1], depth[:, 0], depth[:, -1]])
    border = border[border > 0]
    if len(border) == 0:
        return []
    bg = float(np.median(border))
    # 前景 = 明显比背景近（物体在桌面上，比墙/背景近）
    fg = valid & (depth < bg - bg_margin_mm)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    # 深度→彩色坐标映射
    sh, sw = depth.shape
    rh, rw = rgb.shape[:2]
    sx, sy = sw / rw, sh / rh
    objs = []
    for i in range(1, n):
        x, y, w_, h_, area = stats[i]
        if area < min_area:
            continue
        mask = labels == i
        md = float(depth[mask].mean())
        # 该前景区域的平均颜色（映射到 RGB）
        ys, xs = np.nonzero(mask)
        ry = np.clip((ys / sy).astype(int), 0, rh - 1)
        rx = np.clip((xs / sx).astype(int), 0, rw - 1)
        mrgb = rgb[ry, rx].mean(axis=0)
        # 物理尺寸（用深度 + 名义焦距近似，未标定）
        focal = 640.0
        size_x = w_ / sx * md / focal
        size_y = h_ / sy * md / focal
        objs.append(dict(bbox=(int(x/sx), int(y/sy), int(w_/sx), int(h_/sy)),
                         area=int(area), mean_rgb=mrgb.round(0).astype(int).tolist(),
                         mean_depth_mm=round(md, 0),
                         size_mm=(round(size_x, 1), round(size_y, 1))))
    # 按面积降序
    objs.sort(key=lambda o: -o["area"])
    return objs


def main():
    rgb, depth = capture_rgbd()
    objs = find_objects(rgb, depth)
    print("=" * 60)
    print(f"检测到 {len(objs)} 个前景物体：")
    for i, o in enumerate(objs):
        print(f"  #{i} 包围盒{x1,y1,w,h}=".format(x1=o['bbox']) if False else
              f"  #{i} bbox={o['bbox']} 面积={o['area']}px 颜色BGR={o['mean_rgb']} "
              f"深度={o['mean_depth_mm']}mm 尺寸≈{o['size_mm'][0]}x{o['size_mm'][1]}mm")

    vis = rgb.copy()
    for i, o in enumerate(objs):
        x, y, w_, h_ = o["bbox"]
        cv2.rectangle(vis, (x, y), (x + w_, y + h_), (0, 255, 255), 2)
        cv2.putText(vis, f"#{i} {o['size_mm'][0]}x{o['size_mm'][1]}mm", (x, max(y-6, 12)), 0, .6, (0,255,255), 1)
    cv2.imwrite("/home/user/桌面/jepa+omnihand3/omnihand-vla/objects.png", vis)
    print("已存 objects.png（黄色框=检测到的物体）")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
