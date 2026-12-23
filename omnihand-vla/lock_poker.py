"""扑克牌盒目标锁定：模板匹配 + 深度 → 3D 位置与尺寸，含实时锁定窗口。

用法：
  python lock_poker.py          # 单帧锁定 + 测量测试
  python lock_poker.py --live   # 实时锁定窗口（按 Q 关闭）
"""
import os
import sys

import cv2
import numpy as np

import config

TEMPLATE_PATH = os.path.join(config.ROOT, "box_template.png")
# 已标定的 335L 内参（开流后 camera_param 得到）
COLOR_FX, COLOR_FY = 611.54, 611.54
DEPTH_FX, DEPTH_FY = 408.16, 408.16
COLOR_CX, COLOR_CY = 640.49, 363.0
DEPTH_CX, DEPTH_CY = 423.01, 242.98
WIN = "Gemini 335L | poker box LOCK | Q to close"


def load_template():
    return cv2.imread(TEMPLATE_PATH)


def lock_box(rgb, depth, tmpl):
    """用模板匹配锁定扑克牌盒。返回 dict 或 None。"""
    res = cv2.matchTemplate(rgb, tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if score < 0.5:
        return None
    x, y = loc
    w, h = tmpl.shape[1], tmpl.shape[0]
    # 深度图上对应区域（按分辨率比例映射）
    dh, dw = depth.shape
    rh, rw = rgb.shape[:2]
    dx0, dx1 = int(x * dw / rw), int((x + w) * dw / rw)
    dy0, dy1 = int(y * dh / rh), int((y + h) * dh / rh)
    sub = depth[dy0:dy1, dx0:dx1]
    valid = sub[sub > 0]
    if len(valid) == 0:
        return None
    z = float(np.median(valid))
    # 3D 位置（深度相机系，mm）
    box_cx, box_cy = (dx0 + dx1) / 2, (dy0 + dy1) / 2
    X = (box_cx - DEPTH_CX) / DEPTH_FX * z
    Y = (box_cy - DEPTH_CY) / DEPTH_FY * z
    # 尺寸（mm），用彩色内参 + 深度
    width_mm = w * z / COLOR_FX
    height_mm = h * z / COLOR_FY
    return dict(score=float(score), bbox=(int(x), int(y), int(w), int(h)),
                depth_mm=round(z, 1), xyz_mm=(round(X, 1), round(Y, 1), round(z, 1)),
                size_mm=(round(width_mm, 1), round(height_mm, 1)))


def draw_lock(rgb, info, caption="POKER BOX LOCKED"):
    vis = rgb.copy()
    if info is None:
        cv2.putText(vis, "TARGET LOST", (20, 40), 0, 1.0, (0, 0, 255), 2)
        return vis
    x, y, w, h = info["bbox"]
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cx, cy = x + w // 2, y + h // 2
    cv2.drawMarker(vis, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 26, 2)
    cv2.putText(vis, caption, (x, max(y - 10, 16)), 0, .7, (0, 255, 255), 2)
    cv2.putText(vis, f"score {info['score']:.2f}  Z {info['depth_mm']:.0f} mm  "
                     f"size {info['size_mm'][0]:.0f}x{info['size_mm'][1]:.0f} mm",
                (20, vis.shape[0] - 16), 0, .7, (0, 255, 255), 2)
    return vis


def main():
    tmpl = load_template()
    live = "--live" in sys.argv
    from gemini_cam import capture_rgbd
    import pyorbbecsdk as obs

    if not live:
        rgb, depth = capture_rgbd()
        info = lock_box(rgb, depth, tmpl)
        print("=" * 60)
        if info is None:
            print("未锁定到扑克牌盒（模板匹配得分 < 0.5）。")
            return 1
        print(f"✅ 锁定扑克牌盒  score={info['score']:.2f}")
        print(f"   bbox={info['bbox']}  深度={info['depth_mm']} mm")
        print(f"   相机系位置 XYZ={info['xyz_mm']} mm")
        print(f"   估计尺寸={info['size_mm'][0]:.0f} x {info['size_mm'][1]:.0f} mm")
        vis = draw_lock(rgb, info)
        out = os.path.join(config.ROOT, "lock_poker.png")
        cv2.imwrite(out, vis)
        print(f"已存 {out}")
        print("=" * 60)
        return 0

    # 实时锁定窗口
    ctx = obs.Context()
    dev = ctx.query_devices().get_device_by_index(0)
    pipe = obs.Pipeline(dev)
    cfg = obs.Config()
    cp = pipe.get_stream_profile_list(obs.OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
    dp = pipe.get_stream_profile_list(obs.OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
    cfg.enable_stream(cp)
    cfg.enable_stream(dp)
    pipe.start(cfg)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    try:
        while True:
            fs = pipe.wait_for_frames(1000)
            if fs is None:
                continue
            c, dd = fs.get_color_frame(), fs.get_depth_frame()
            if c is None or dd is None:
                continue
            rgb = cv2.imdecode(np.frombuffer(bytes(c.get_data()), np.uint8), cv2.IMREAD_COLOR)
            depth = np.frombuffer(dd.get_data(), np.uint16).reshape(dd.get_height(), dd.get_width())
            info = lock_box(rgb, depth, tmpl)
            vis = draw_lock(rgb, info)
            cv2.imshow(WIN, vis)
            if cv2.waitKey(1) in (27, 113) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
