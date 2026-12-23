"""335L 实时窗口：立放+平放双模板锁定盒子（黄框 + 得分/深度/尺寸），便于对齐手和盒子。"""
import os
import sys

import cv2
import numpy as np

import config
from grasp_watch import Cam
from lock_poker import lock_box, load_template

WIN = "335L | box lock (dual template) | Q to close"


def main():
    templates = [("upright", load_template())]
    flat = os.path.join(config.ROOT, "box_template_flat.png")
    if os.path.exists(flat):
        templates.append(("flat", cv2.imread(flat)))

    cam = Cam()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    try:
        while True:
            rgb, depth = cam.grab(1000)
            if rgb is None:
                continue
            vis = rgb.copy()
            best, used = None, None
            for name, tmpl in templates:
                s = lock_box(rgb, depth, tmpl)
                if s is not None and (best is None or s["score"] > best["score"]):
                    best, used = s, name
            if best is not None and best["score"] >= 0.5:
                x, y, w, h = best["bbox"]
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
                cv2.drawMarker(vis, (x + w // 2, y + h // 2), (0, 255, 255), cv2.MARKER_CROSS, 26, 2)
                cv2.putText(vis, f"{used} {best['score']:.2f}  Z {best['depth_mm']:.0f}mm  "
                                 f"{best['size_mm'][0]:.0f}x{best['size_mm'][1]:.0f}mm",
                            (x, max(y - 10, 18)), 0, .7, (0, 255, 255), 2)
            else:
                cv2.putText(vis, "no box", (20, 40), 0, 1.0, (0, 0, 255), 2)
            cv2.imshow(WIN, vis)
            if cv2.waitKey(1) in (27, 113) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
