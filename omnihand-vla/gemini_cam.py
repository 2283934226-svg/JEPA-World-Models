"""Gemini 335L 真实相机采集模块：RGB-D 抓取 + 颜色物体/放置标记检测。

与仿真 RGBGoal 沿用同一套颜色阈值：
  橙色物体 = (R-B>60) & (G-B>15) & (R>100)
  蓝色放置标记 = (B>105) & (B-G>65) & (B-R>65)

用法：python gemini_cam.py  # 抓一帧并保存 /tmp/335l_rgb.png（含检测叠加）
"""
import sys

import numpy as np


def capture_rgbd(max_tries=20):
    """抓一帧 RGB(BGR) + 深度(mm)，返回 (rgb, depth) 或抛异常。"""
    import pyorbbecsdk as obs
    import cv2

    ctx = obs.Context()
    devs = ctx.query_devices()
    if devs.get_count() == 0:
        raise RuntimeError("未检测到 335L。检查 USB 连接，或关闭 OrbbecViewer（它独占相机）。")
    dev = devs.get_device_by_index(0)
    pipe = obs.Pipeline(dev)
    config = obs.Config()
    cp = pipe.get_stream_profile_list(obs.OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
    dp = pipe.get_stream_profile_list(obs.OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
    config.enable_stream(cp)
    config.enable_stream(dp)
    pipe.start(config)

    rgb = depth = None
    try:
        for _ in range(max_tries):
            fs = pipe.wait_for_frames(1000)
            if fs is None:
                continue
            c = fs.get_color_frame()
            dd = fs.get_depth_frame()
            if c is not None:
                data = bytes(c.get_data())
                if "MJPG" in str(c.get_format()):
                    rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                else:
                    rgb = np.frombuffer(data, np.uint8).reshape(c.get_height(), c.get_width(), 3)
            if dd is not None:
                depth = np.frombuffer(dd.get_data(), np.uint16).reshape(dd.get_height(), dd.get_width())
            if rgb is not None and depth is not None:
                break
    finally:
        pipe.stop()
    if rgb is None:
        raise RuntimeError("彩色流未取到帧（MJPG 解码问题）。")
    return rgb, depth


def detect(rgb):
    """在 BGR 图上检测蓝色放置标记与橙色物体，返回像素坐标数组 (x, y)。"""
    b, g, r = np.moveaxis(rgb.astype(np.int16), -1, 0)
    by, bx = np.nonzero((b > 105) & (b - g > 65) & (b - r > 65))   # 蓝色标记
    oy, ox = np.nonzero((r - b > 60) & (g - b > 15) & (r > 100))   # 橙色物体
    return (bx, by), (ox, oy)


def main():
    import cv2
    rgb, depth = capture_rgbd()
    (bx, by), (ox, oy) = detect(rgb)
    print(f"RGB {rgb.shape}  深度 {depth.shape}")

    out = rgb.copy()
    if len(bx) >= 12:
        bcx, bcy = int(bx.mean()), int(by.mean())
        cv2.drawMarker(out, (bcx, bcy), (80, 255, 60), cv2.MARKER_CROSS, 20, 2)
        print(f"蓝色放置标记: 像素 ({bcx},{bcy})")
    else:
        print("未检测到蓝色放置标记")
    if len(ox) >= 12:
        ocx, ocy = int(ox.mean()), int(oy.mean())
        cv2.drawMarker(out, (ocx, ocy), (255, 40, 30), cv2.MARKER_CROSS, 20, 2)
        # 深度对齐是近似的：用同一像素位置采样深度
        hy, hx = min(ocy, depth.shape[0]-1), min(ocx, depth.shape[1]-1)
        d = float(depth[hy, hx]) if depth[hy, hx] > 0 else float("nan")
        print(f"橙色物体: 像素 ({ocx},{ocy})  该点深度 {d:.0f} mm")
    else:
        print("未检测到橙色物体")

    cv2.imwrite("/tmp/335l_rgb.png", out)
    print("已存 /tmp/335l_rgb.png（含检测叠加）")


if __name__ == "__main__":
    sys.exit(main())
