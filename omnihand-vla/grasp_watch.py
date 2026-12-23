"""335L 视觉触发停止的抓取：
OPEN → 细步闭合（同时用 335L 跟踪盒子）→ 检测到盒子被提起 → 立即停止加力
→ 保持 3s → 张开放下。

识别「提起」的依据：模板匹配的盒子中心相对基线向上移动 >25px，
或盒子深度相对基线变化 >40mm。
"""
import json
import time

import cv2
import numpy as np
import pyorbbecsdk as obs

import real_hand
from map_sim_to_real import sim_closed_target

OPEN = np.array([0.0, -0.2, 0.0, 0.0, 0.35, 0.35, 0.0, 0.35, 0.0, 0.35])
LIFT_DY = 25      # 像素，盒子中心上移超过它 = 被提起
LIFT_DZ = 40      # mm，深度变化超过它 = 被提起
HOLD_S = 3.0


class Cam:
    def __init__(self):
        ctx = obs.Context()
        dev = ctx.query_devices().get_device_by_index(0)
        self.pipe = obs.Pipeline(dev)
        cfg = obs.Config()
        cp = self.pipe.get_stream_profile_list(obs.OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
        dp = self.pipe.get_stream_profile_list(obs.OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
        cfg.enable_stream(cp)
        cfg.enable_stream(dp)
        self.pipe.start(cfg)

    def grab(self, timeout=300):
        fs = self.pipe.wait_for_frames(timeout)
        if fs is None:
            return None, None
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        rgb = depth = None
        if c is not None:
            rgb = cv2.imdecode(np.frombuffer(bytes(c.get_data()), np.uint8), cv2.IMREAD_COLOR)
        if d is not None:
            depth = np.frombuffer(d.get_data(), np.uint16).reshape(d.get_height(), d.get_width())
        return rgb, depth

    def close(self):
        self.pipe.stop()


def box_state(rgb, depth, tmpl):
    if rgb is None:
        return None
    res = cv2.matchTemplate(rgb, tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if score < 0.4:
        return None
    x, y = loc
    w, h = tmpl.shape[1], tmpl.shape[0]
    cx, cy = x + w / 2, y + h / 2
    dh, dw = depth.shape
    rh, rw = rgb.shape[:2]
    dx0, dx1 = int(x * dw / rw), int((x + w) * dw / rw)
    dy0, dy1 = int(y * dh / rh), int((y + h) * dh / rh)
    sub = depth[dy0:dy1, dx0:dx1]
    valid = sub[sub > 0]
    z = float(np.median(valid)) if len(valid) else float("nan")
    return dict(score=float(score), cx=float(cx), cy=float(cy), z=z)


def main():
    hand = real_hand.connect()
    hand.set_all_current_thresholds([1000] * 10)
    real_hand.move_to(hand, OPEN, verbose=False)
    print("OPEN ok", flush=True)

    tmpl = cv2.imread("box_template.png")
    cam = Cam()
    base = None
    for _ in range(20):
        rgb, depth = cam.grab(500)
        st = box_state(rgb, depth, tmpl)
        if st is not None:
            base = st
            break
    if base is None:
        print("未检测到盒子基线，退出", flush=True)
        cam.close(); return
    print(f"基线: cx={base['cx']:.1f} cy={base['cy']:.1f} z={base['z']:.0f}", flush=True)

    policy = json.load(open("../jepa-v11/policy.json"))
    closed = np.clip(sim_closed_target(policy["front"]),
                     real_hand.SDK_LIMITS[:, 0], real_hand.SDK_LIMITS[:, 1])
    start = real_hand.read(hand)
    steps = 300

    lifted = False
    for i in range(1, steps + 1):
        cmd = start + (closed - start) * i / steps
        hand.set_all_active_joint_angles(cmd.tolist())
        time.sleep(0.1)
        cur = list(hand.get_all_current_reports())
        peak = max(cur) if cur else 0
        st = None
        rgb, depth = cam.grab(120)
        if rgb is not None:
            st = box_state(rgb, depth, tmpl)
        if st is not None:
            dy = base["cy"] - st["cy"]
            dz = base["z"] - st["z"]
            moved = abs(dy) > LIFT_DY or abs(dz) > LIFT_DZ or st["score"] < 0.45
            if i % 10 == 0 or abs(dy) > 10 or abs(dz) > 20:
                print(f"{i:3d}/300 peak={peak} box cy={st['cy']:.1f} (dy={dy:+.1f}) "
                      f"z={st['z']:.0f} (dz={dz:+.0f}) score={st['score']:.2f}", flush=True)
            if moved:
                lifted = True
                print(f"BOX MOVED/LIFTED at step {i} (dy={dy:+.1f} dz={dz:+.0f} score={st['score']:.2f}) -> 停止加力", flush=True)
                break
        else:
            if i % 20 == 0:
                print(f"{i:3d}/300 peak={peak} box lost", flush=True)

    print(f"保持 {HOLD_S}s ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < HOLD_S:
        time.sleep(0.5)
        cur = list(hand.get_all_current_reports())
        print(f"  +{time.time()-t0:.1f}s peak={max(cur) if cur else 0}", flush=True)

    print("慢速张开...", flush=True)
    real_hand.move_to(hand, OPEN, verbose=False)
    cam.close()
    print("完成", flush=True)


if __name__ == "__main__":
    main()
