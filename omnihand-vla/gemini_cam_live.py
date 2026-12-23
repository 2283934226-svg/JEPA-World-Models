"""Gemini 335L 实时取景窗口：RGB + 深度 + 颜色检测叠加。

左边 RGB（红叉=橙色物体，绿叉=蓝色放置标记），右边深度伪彩。
按 Q 或 ESC 关闭。关闭前先确认没有 OrbbecViewer 占用相机。
"""
import sys

import cv2
import numpy as np

import pyorbbecsdk as obs

from gemini_cam import detect

WIN = "Gemini 335L live | Q to close"


def main():
    ctx = obs.Context()
    devs = ctx.query_devices()
    if devs.get_count() == 0:
        print("未检测到 335L：检查 USB 或关闭 OrbbecViewer。")
        return 1
    dev = devs.get_device_by_index(0)
    pipe = obs.Pipeline(dev)
    config = obs.Config()
    cp = pipe.get_stream_profile_list(obs.OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
    dp = pipe.get_stream_profile_list(obs.OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
    config.enable_stream(cp)
    config.enable_stream(dp)
    pipe.start(config)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1440, 700)

    try:
        while True:
            fs = pipe.wait_for_frames(1000)
            if fs is None:
                continue
            c = fs.get_color_frame()
            dd = fs.get_depth_frame()
            rgb = depth = None
            if c is not None:
                data = bytes(c.get_data())
                if "MJPG" in str(c.get_format()):
                    rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                else:
                    rgb = np.frombuffer(data, np.uint8).reshape(c.get_height(), c.get_width(), 3)
            if dd is not None:
                depth = np.frombuffer(dd.get_data(), np.uint16).reshape(dd.get_height(), dd.get_width())

            if rgb is None:
                continue
            vis = rgb.copy()
            (bx, by), (ox, oy) = detect(rgb)
            if len(bx) >= 12:
                cv2.drawMarker(vis, (int(bx.mean()), int(by.mean())), (80, 255, 60),
                               cv2.MARKER_CROSS, 24, 2)
                cv2.putText(vis, "target", (int(bx.mean()) + 12, int(by.mean())), 0, .6, (80, 255, 60), 1)
            if len(ox) >= 12:
                ocx, ocy = int(ox.mean()), int(oy.mean())
                cv2.drawMarker(vis, (ocx, ocy), (40, 40, 255), cv2.MARKER_CROSS, 24, 2)
                cv2.putText(vis, "object", (ocx + 12, ocy), 0, .6, (40, 40, 255), 1)
                if depth is not None:
                    hy = int(ocy * depth.shape[0] / rgb.shape[0])
                    hx = int(ocx * depth.shape[1] / rgb.shape[1])
                    d = float(depth[hy, hx]) if depth[hy, hx] > 0 else float("nan")
                    cv2.putText(vis, f"depth {d:.0f} mm", (12, 40), 0, .7, (255, 220, 120), 2)

            if depth is not None:
                dvis = (depth / 16).astype(np.uint8)
                dvis = cv2.applyColorMap(dvis, cv2.COLORMAP_TURBO)
                dvis = cv2.resize(dvis, (rgb.shape[1] * 2 // 3, rgb.shape[0]))
                panel = np.concatenate([vis, dvis], axis=1)
            else:
                panel = vis
            cv2.imshow(WIN, panel)
            if cv2.waitKey(1) in (27, 113) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
