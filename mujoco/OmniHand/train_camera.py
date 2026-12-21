#!/usr/bin/env python3
"""Continue OmniHand 3 PPO with RGB goal localization and new objects."""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

from train import Actor, Live, Task, TRAIN_DIR, initial_actors, load, save

DIRECTORY = TRAIN_DIR / "camera"
KIND = mj.mjtGeom
EXTRA = (
    ("tall_cylinder", KIND.mjGEOM_CYLINDER, [0.024, 0.034, 0], 0.034, 0),
    ("rectangular_block", KIND.mjGEOM_BOX, [0.018, 0.029, 0.025], 0.025, 1),
    ("ellipsoid", KIND.mjGEOM_ELLIPSOID, [0.023, 0.028, 0.025], 0.025, 2),
    ("capsule", KIND.mjGEOM_CAPSULE, [0.021, 0.011, 0], 0.032, 2),
    ("wide_cylinder", KIND.mjGEOM_CYLINDER, [0.031, 0.023, 0], 0.023, 0),
    ("short_block", KIND.mjGEOM_BOX, [0.024, 0.023, 0.018], 0.018, 1),
)
NAMES = ("cylinder", "box", "sphere", *(item[0] for item in EXTRA))
TRAIN_SHAPES = tuple(range(7))
NOVEL_SHAPES = (7, 8)


class RGBGoal:
    """Segment the blue target, then intersect its camera ray with the tray."""

    def __init__(self, model):
        self.width, self.height = 256, 192
        self.renderer = mj.Renderer(model, height=self.height, width=self.width)
        self.index = model.camera("goal_camera").id
        self.focal = (self.height / 2) / np.tan(np.deg2rad(model.cam_fovy[self.index]) / 2)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0
        self.options.sitegroup[4] = 1

    def locate(self, data):
        self.renderer.update_scene(data, camera=self.index, scene_option=self.options)
        rgb = self.renderer.render()
        self.last_rgb = rgb
        red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
        rows, cols = np.nonzero((blue > 105) & (blue - green > 65) & (blue - red > 65))
        if len(rows) < 12:
            raise RuntimeError("Goal marker not visible in the RGB camera frame")
        pixel_ray = np.array(
            [(cols.mean() + 0.5 - self.width / 2) / self.focal,
             (self.height / 2 - rows.mean() - 0.5) / self.focal, -1.0]
        )
        origin = data.cam_xpos[self.index]
        ray = data.cam_xmat[self.index].reshape(3, 3) @ pixel_ray
        distance = (0.002 - origin[2]) / ray[2]
        return (origin + distance * ray)[:2]

    def close(self):
        self.renderer.close()


def make_cases(seed, shapes, repeats, span=1.0):
    rng = np.random.default_rng(seed)
    return [sample(rng, shape, span) for _ in range(repeats) for shape in shapes]


def sample(rng, shape, span):
    return (shape, rng.uniform(-0.009, 0.009, 2) * span,
            rng.uniform(-np.array([0.048, 0.046]), [0.048, 0.046]) * span)


def evaluate(task, actors, cases):
    counts = {NAMES[case[0]]: 0 for case in cases}
    rewards, vision_errors = [], []
    for case in cases:
        reward, _, success, _ = task.episode(actors, case)
        counts[NAMES[case[0]]] += int(success)
        rewards.append(reward)
        vision_errors.append(task.goal_error_m)
    return float(np.mean(rewards)), counts, float(np.max(vision_errors))


def teach(task, args, live):
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    actors = initial_actors(True)
    load(actors, TRAIN_DIR / "calibrated")
    validation = make_cases(args.seed + 100, TRAIN_SHAPES, 2)
    test_seen = make_cases(args.seed + 200, TRAIN_SHAPES, 8)
    test_novel = make_cases(args.seed + 201, NOVEL_SHAPES, 12)
    starting = [Actor(*actor.weights.shape) for actor in actors]
    for copy, previous in zip(starting, actors, strict=True):
        copy.weights[:] = previous.weights
    best = None
    with (DIRECTORY / "progress.csv").open("w", encoding="utf-8", buffering=1) as log:
        log.write("episodes,training_reward,training_success,validation_reward,validation_success,max_camera_error_mm\n")
        for start in range(0, args.episodes, 28):
            count = min(28, args.episodes - start)
            sigma = 0.24 - 0.12 * start / args.episodes
            batch = []
            for index in range(start, start + count):
                shape = index % len(TRAIN_SHAPES)
                case = sample(rng, shape, min(1.0, 0.45 + index / 270))
                draw = watch(task, live, f"LIVE PPO {index + 1}/{args.episodes} | {NAMES[shape]}") \
                    if live and index % args.watch_every == 0 else None
                episode = task.episode(actors, case, rng, sigma, draw)
                batch.append(episode)
                if draw is not None:
                    draw(f"{'Success' if episode[2] else 'Miss'} | reward {episode[0]:.2f}")
            if best is None:
                baseline = evaluate(task, starting, validation)
                print(f"Before training | validation {baseline[1]} | camera max {baseline[2]*1000:.1f} mm", flush=True)
            for i, actor in enumerate(actors):
                actor.update([r[3][i] for r in batch], np.array([r[i] for r in batch]), sigma)
            reward, scores, camera_error = evaluate(task, actors, validation)
            score = sum(scores.values()), reward
            if best is None or score > best:
                best = score
                save(actors, DIRECTORY)
            train_reward = np.mean([r[0] for r in batch])
            train_success = sum(r[2] for r in batch)
            completed = start + count
            print(f"{completed}/{args.episodes} | train {train_success}/{count} | "
                  f"validation {score[0]}/{len(validation)} | max camera error {camera_error*1000:.1f} mm", flush=True)
            log.write(f"{completed},{train_reward:.4f},{train_success},{reward:.4f},{score[0]},{camera_error*1000:.3f}\n")
    load(actors, DIRECTORY)
    lines = []
    for label, cases in (("Training shapes, held-out poses (8 per object)", test_seen),
                         ("Unseen shapes and poses (12 per object)", test_novel)):
        base = evaluate(task, starting, cases)
        trained = evaluate(task, actors, cases)
        lines.extend((label, f"Prior: {base[1]}, reward {base[0]:.3f}",
                      f"PPO:   {trained[1]}, reward {trained[0]:.3f}",
                      f"Max RGB target error: {trained[2] * 1000:.2f} mm", ""))
    report = "\n".join(lines)
    print(report, flush=True)
    (DIRECTORY / "evaluation.txt").write_text(report, encoding="utf-8")
    return actors


def watch(task, live, title):
    def draw(phase):
        x, y = task.goal_estimate
        live.title = title
        live.draw(f"{phase} | RGB goal x={x*100:.1f}, y={y*100:.1f} cm")
    return draw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=392)
    parser.add_argument("--watch-every", type=int, default=17)
    parser.add_argument("--seed", type=int, default=57)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    if min(args.episodes, args.watch_every) < 1 or (args.headless and args.play):
        parser.error("positive counts required; playback needs a viewer")
    task = Task(extra_objects=EXTRA, camera_goal=RGBGoal)
    try:
        if args.headless:
            teach(task, args, None)
            return
        from mujoco import viewer
        with viewer.launch_passive(task.model, task.data, show_left_ui=False, show_right_ui=False) as window:
            live = Live(window)
            window.opt.sitegroup[4] = 1
            if args.play:
                actors = initial_actors(True)
                load(actors, DIRECTORY)
            else:
                actors = teach(task, args, live)
            for case in make_cases(args.seed + 202, (*TRAIN_SHAPES, *NOVEL_SHAPES), 40):
                if not window.is_running():
                    break
                draw = watch(task, live, f"PPO replay | {NAMES[case[0]]}")
                result = task.episode(actors, case, draw=draw)
                for _ in range(25):
                    draw("Success" if result[2] else "Miss")
    finally:
        task.camera_goal.close()


if __name__ == "__main__":
    main()
