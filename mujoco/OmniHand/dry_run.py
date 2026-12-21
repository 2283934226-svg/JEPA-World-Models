#!/usr/bin/env python3
"""Camera-to-policy preview. Reads only the selected camera and draws locally."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2 as cv
import mujoco as mj
import numpy as np

from demo import PICK, LIFT, reset
from train import TARGET_CENTER, Task, initial_actors, load
from train_camera import DIRECTORY

ROOT = Path(__file__).resolve().parent.parent
X2_SCENE = ROOT / ("sim_mujoco-x86-v1.0.0-20260522/configuration/robot/"
                   "lx2501_3_t2d5/model_info/scene.xml")
WINDOW = "X2 + OmniHand 3 | DRY RUN"
BOARD = cv.aruco.CharucoBoard((7, 5), 0.025, 0.018,
                              cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50))


@dataclass
class Frame:
    bgr: np.ndarray
    intrinsic: np.ndarray
    distortion: np.ndarray
    rotation: np.ndarray | None = None
    origin: np.ndarray | None = None

    def project(self, xyz):
        rotated = np.column_stack([self.rotation[:, 0], -self.rotation[:, 1], -self.rotation[:, 2]])
        pixels, _ = cv.projectPoints(np.array(xyz), cv.Rodrigues(rotated)[0], self.origin,
                                     self.intrinsic, self.distortion)
        return np.rint(pixels.reshape(-1, 2)).astype(np.int32)

    def on_plane(self, pixel, z):
        undistorted = cv.undistortPoints(np.array(pixel, dtype=float).reshape(1, 1, 2),
                                         self.intrinsic, self.distortion).ravel()
        ray = self.rotation.T @ np.r_[undistorted, 1.0]
        camera = -self.rotation.T @ self.origin
        distance = (-z - camera[2]) / ray[2]
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Camera ray does not intersect the registered table")
        world = camera + distance * ray
        return np.array([world[0], -world[1]])

    def register_board(self):
        corners, ids, _, _ = cv.aruco.CharucoDetector(BOARD).detectBoard(self.bgr)
        if ids is None or len(ids) < 8:
            raise ValueError("Show the fixed 7x5 ChArUco board (at least 8 corners)")
        xyz, uv = BOARD.matchImagePoints(corners, ids)
        valid, rotation, translation = cv.solvePnP(xyz, uv, self.intrinsic, self.distortion)
        if not valid:
            raise ValueError("ChArUco pose solve failed")
        fit, _ = cv.projectPoints(xyz, rotation, translation, self.intrinsic, self.distortion)
        if np.sqrt(np.mean(np.sum((uv.reshape(-1, 2) - fit.reshape(-1, 2)) ** 2, axis=1))) > 1.8:
            raise ValueError("ChArUco registration error is too high")
        self.rotation = cv.Rodrigues(rotation)[0]
        self.origin = translation.ravel()


class Gemini:
    def __init__(self):
        import pyorbbecsdk as ob
        devices = ob.Context().query_devices()
        matches = [devices.get_device_by_index(i) for i in range(devices.get_count())
                   if "335L" in devices.get_device_by_index(i).get_device_info().get_name().upper()]
        if len(matches) != 1:
            raise ValueError(f"Expected one Gemini 335L; found {len(matches)}")
        self.pipeline = ob.Pipeline(matches[0])
        profiles = self.pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        profile = profiles.get_video_stream_profile(0, 0, ob.OBFormat.RGB, 0)
        config = ob.Config()
        config.enable_stream(profile)
        self.pipeline.start(config)
        intr = profile.get_intrinsic()
        dist = profile.get_distortion()
        self.intrinsic = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.]])
        self.distortion = np.array([dist.k1, dist.k2, dist.p1, dist.p2, dist.k3,
                                    dist.k4, dist.k5, dist.k6])

    def read(self):
        frames = self.pipeline.wait_for_frames(500)
        color = frames.get_color_frame() if frames else None
        if color is None:
            raise ValueError("No RGB frame from Gemini")
        rgb = np.frombuffer(color.get_data(), np.uint8).reshape(color.get_height(), color.get_width(), 3)
        return Frame(cv.cvtColor(rgb, cv.COLOR_RGB2BGR), self.intrinsic, self.distortion)

    def close(self):
        self.pipeline.stop()


def locate(frame):
    hsv = cv.cvtColor(frame.bgr, cv.COLOR_BGR2HSV)
    blue, green, red = np.moveaxis(frame.bgr.astype(np.int16), -1, 0)
    goal_mask = ((blue > 105) & (blue - green > 65) & (blue - red > 65)).astype(np.uint8)
    points = []
    for mask, label in ((cv.inRange(hsv, (4, 85, 95), (33, 255, 255)), "orange cylinder"),
                        (goal_mask, "blue goal")):
        count, _, stats, centers = cv.connectedComponentsWithStats(mask)
        plausible = [i for i in range(1, count) if 35 <= stats[i, cv.CC_STAT_AREA] <= mask.size * 0.08]
        if not plausible:
            raise ValueError(f"Could not see the {label}")
        points.append(centers[max(plausible, key=lambda i: stats[i, cv.CC_STAT_AREA])])
    return points


def sample_frame(task):
    """Render the same camera input a real run expects."""
    model, data = task.model, task.data
    model.site("goal").pos[:2] = [0.04012, 0.12071]
    reset(model, data, PICK + LIFT)
    data.mocap_pos[0] = [1.0, 0, 0.2]
    for i, name in enumerate(task.bodies[1:], 1):
        data.joint(f"{name}_free").qpos[:3] = [4 + i, 4, -1]
    mj.mj_forward(model, data)
    index = model.camera("goal_camera").id
    camera = data.cam_xpos[index].copy()
    with mj.Renderer(model, height=360, width=480) as renderer:
        renderer.update_scene(data, camera=index, scene_option=task.camera_goal.options)
        bgr = cv.cvtColor(renderer.render(), cv.COLOR_RGB2BGR)
    f = 180 / np.tan(np.deg2rad(model.cam_fovy[index]) / 2)
    rot = np.diag([1., -1., -1.])
    return Frame(bgr, np.array([[f, 0, 239.5], [0, f, 179.5], [0, 0, 1.]]),
                 np.zeros(5), np.eye(3), -rot @ camera)


def plan(task, frame, actors):
    source_px, goal_px = locate(frame)
    source_xy = frame.on_plane(source_px, 0.050)
    target_xy = frame.on_plane(goal_px, 0.002)
    target = target_xy - source_xy
    if np.any(np.abs(target - TARGET_CENTER) > [0.048, 0.046]):
        raise ValueError("Goal outside the PPO preview area relative to the cylinder")
    waypoints, frames = [], []

    def trace(label, position, angles, steps):
        waypoints.append((label, position, angles, steps))

    def sample(label):
        frames.append((label, task.data.qpos.copy(), task.data.mocap_pos.copy(), task.data.ctrl.copy()))

    # Plan on a physics copy using only the locations recovered from the input image.
    original = task.camera_goal
    task.camera_goal = None
    try:
        result = task.episode(actors, (0, np.zeros(2), target - TARGET_CENTER), trace=trace, draw=sample)
    finally:
        task.camera_goal = original
    xyz = np.array([p[1] for p in waypoints])
    xyz[:, :2] += source_xy
    return (source_px, goal_px), frame.project(xyz), source_xy, waypoints, frames, bool(result[2])


def title(image, string, row=23, color=(255, 255, 255)):
    cv.putText(image, string, (12, row), cv.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv.LINE_AA)
    cv.putText(image, string, (12, row), cv.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv.LINE_AA)


def capture(camera, check):
    if check:
        result = camera.read()
        result.register_board()
        return result
    while True:
        frame = camera.read()
        overlay = frame.bgr.copy()
        ready = False
        try:
            frame.register_board()
            points = locate(frame)
            for point in points:
                cv.circle(overlay, tuple(np.rint(point).astype(int)), 12, (230, 255, 250), 2)
            offset = frame.on_plane(points[1], 0.002) - frame.on_plane(points[0], 0.050)
            if np.any(np.abs(offset - TARGET_CENTER) > [0.048, 0.046]):
                raise ValueError("Move the blue marker inside the trained placement area")
            status = "Markers detected. Press P to preview the plan."
            ready = True
        except ValueError as exc:
            status = str(exc)
        title(overlay, "Gemini 335L | LIVE RGB | no actuation")
        title(overlay, status, 47)
        cv.imshow(WINDOW, overlay)
        key = cv.waitKey(30) & 255
        if key in (27, ord("q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
            return None
        if ready and key == ord("p"):
            return frame


def registration(path):
    transform = np.asarray(json.loads(path.read_text())["board_to_x2_world_4x4"], dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-4)):
        raise ValueError("X2 registration must be a rigid 4x4 transform in metres")
    return transform


class X2Preview:
    """Position-only IK on the local X2 model, using a nominal table transform."""

    def __init__(self, frames, source, transform):
        self.model = mj.MjModel.from_xml_path(str(X2_SCENE))
        self.data = mj.MjData(self.model)
        names = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                 "wrist_yaw", "wrist_pitch", "wrist_roll")
        joints = np.array([self.model.joint(f"right_{name}_joint").id for name in names])
        self.position = self.model.jnt_qposadr[joints]
        self.dofs = self.model.jnt_dofadr[joints]
        self.bounds = self.model.jnt_range[joints].T
        self.wrist = self.model.body("right_wrist_roll_link").id
        self.jacobian = np.zeros((3, self.model.nv))
        self.data.qpos[self.position[3]] = -0.9
        self.registered = transform is not None
        self.poses, self.errors = [], []
        for _, _, mocap, _ in frames:
            if self.registered:
                goal = (transform @ np.r_[mocap[0] + np.r_[source, 0.0], 1.0])[:3]
            else:
                goal = np.array([0.29, -0.39, 0.73]) + mocap[0]
            self.errors.append(self.solve(goal))
            self.poses.append(self.data.qpos.copy())
        self.view = mj.MjvCamera()
        self.view.lookat[:] = [0.11, -0.06, 0.89]
        self.view.distance, self.view.azimuth, self.view.elevation = 1.82, 137, -12
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0

    def solve(self, goal):
        for _ in range(45):
            mj.mj_kinematics(self.model, self.data)
            mj.mj_comPos(self.model, self.data)
            error = goal - self.data.xpos[self.wrist]
            if np.linalg.norm(error) < 0.001:
                break
            mj.mj_jacBody(self.model, self.data, self.jacobian, None, self.wrist)
            jac = self.jacobian[:, self.dofs]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.001 * np.eye(3), error)
            proposed = self.data.qpos[self.position] + np.clip(delta, -0.09, 0.09)
            self.data.qpos[self.position] = np.clip(proposed, *self.bounds)
        mj.mj_kinematics(self.model, self.data)
        return np.linalg.norm(goal - self.data.xpos[self.wrist])

    def draw(self, renderer, index):
        self.data.qpos[:] = self.poses[index]
        mj.mj_forward(self.model, self.data)
        renderer.update_scene(self.data, camera=self.view, scene_option=self.options)
        image = cv.cvtColor(renderer.render(), cv.COLOR_RGB2BGR)
        title(image, "X2 RIGHT ARM | offline IK")
        title(image, "Registered board / position only" if self.registered else "Nominal table / position only", 45)
        title(image, f"Wrist error: {self.errors[index] * 1000:.1f} mm", 337)
        title(image, "Mount and collision not qualified", 366)
        return image


def preview(args, task, actors, camera):
    model, data = task.model, task.data
    optical = sample_frame(task) if camera is None else capture(camera, args.check)
    if optical is None:
        return
    source, pixels, source_table, waypoints, frames, success = plan(task, optical, actors)
    transform = registration(args.x2_registration) if args.x2_registration else None
    x2 = X2Preview(frames, source_table, transform)
    print(f"source={'Gemini 335L' if camera else 'simulated RGB'}; phases={len(waypoints)}; "
          f"simulation grasp={'pass' if success else 'miss'}; X2 position IK max error="
          f"{max(x2.errors) * 1000:.1f} mm; actuator outputs=0", flush=True)
    if args.check:
        return
    left = optical.bgr.copy()
    cv.polylines(left, [pixels], False, (250, 230, 100), 2, cv.LINE_AA)
    for pixel, name in zip(source, ("OBJECT", "GOAL"), strict=True):
        p = tuple(np.rint(pixel).astype(int))
        cv.circle(left, p, 11, (230, 255, 254), 2)
        cv.putText(left, name, (p[0] + 9, p[1] - 11), cv.FONT_HERSHEY_SIMPLEX, .44,
                   (255, 255, 255), 1, cv.LINE_AA)
    for i, point in enumerate(pixels):
        cv.circle(left, point, 4, (250, 230, 100), -1)
        cv.putText(left, str(i + 1), point + [5, 13], cv.FONT_HERSHEY_SIMPLEX, .38,
                   (250, 230, 100), 1, cv.LINE_AA)
    left = cv.resize(left, (520, 390))
    title(left, "Gemini 335L RGB snapshot" if camera else "DEMO INPUT | MuJoCo RGB")
    title(left, "Detected cylinder and blue placement marker", 45)

    view = mj.MjvCamera()
    view.lookat[:] = [0.025, 0.06, 0.13]
    view.distance, view.azimuth, view.elevation = 0.52, 133, -23
    step, playing = 0, False
    with (mj.Renderer(model, height=390, width=435) as renderer,
          mj.Renderer(x2.model, height=390, width=350) as x2_renderer):
        while True:
            label, qpos, mocap, control = frames[step]
            data.qpos[:], data.mocap_pos[:], data.ctrl[:] = qpos, mocap, control
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=view, scene_option=task.camera_goal.options)
            right = cv.cvtColor(renderer.render(), cv.COLOR_RGB2BGR)
            title(right, "SIMULATION ONLY | OmniHand 3 candidate")
            title(right, "Pose preview | no commands sent", 45)
            title(right, f"{label} | wrist {np.round(mocap[0] * 100, 1)} cm", 99)
            title(right, f"Finger target max: {np.max(np.abs(control)):.2f} rad", 122)
            title(right, f"Policy contact check: {'PASS' if success else 'FAIL'}", 337)
            title(right, "Space: play/pause  R: capture/replan  Q: quit", 366)
            cv.imshow(WINDOW, np.hstack([left, right, x2.draw(x2_renderer, step)]))
            key = cv.waitKey(28) & 255
            if key in (27, ord("q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                return
            if key == ord("r"):
                return True
            if key == 32:
                if step == len(frames) - 1:
                    step = 0
                playing = not playing
            if playing:
                step = min(step + 1, len(frames) - 1)
                playing = step < len(frames) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true", help="use actual Gemini 335L RGB")
    parser.add_argument("--check", action="store_true", help="compute one plan without opening a window")
    parser.add_argument("--x2-registration", type=Path, help="measured board-to-X2 world transform in metres")
    args = parser.parse_args()
    if args.x2_registration and not args.camera:
        parser.error("--x2-registration requires the real ChArUco camera frame")
    from train_camera import EXTRA, RGBGoal
    actors = initial_actors(True)
    load(actors, DIRECTORY)
    camera = None
    task = None
    try:
        if args.camera:
            camera = Gemini()
        task = Task(extra_objects=EXTRA, camera_goal=RGBGoal)
        if not args.check:
            cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
            cv.resizeWindow(WINDOW, 1340, 440)
        while preview(args, task, actors, camera):
            continue
    except (RuntimeError, ValueError, ImportError, KeyError, OSError) as exc:
        parser.exit(2, f"Dry run unavailable: {exc}\n")
    finally:
        if task is not None:
            task.camera_goal.close()
        if camera is not None:
            camera.close()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
