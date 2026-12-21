"""Residual PPO on force-limited OmniHand 3 with RGB target localization."""
import argparse
import csv
import json
import time
from contextlib import nullcontext

from train_camera import RGBGoal, EXTRA, KIND
import mujoco as mj
import numpy as np
from train import Actor, TRAIN_DIR, load, save
from grasp_checked import (MAX_OVERLAP, TARGET, TEST_CLOSED, TEST_OPEN, TEST_PICK,
                           Trial, build, paint_contacts)

DIRECTORY = TRAIN_DIR / "strict_rgb"
OBJECTS = (
    ("box", KIND.mjGEOM_BOX, [.023, .023, .025], .025, 1),
    ("sphere", KIND.mjGEOM_SPHERE, [.026, 0, 0], .026, 2),
    *EXTRA[:3], *EXTRA[4:])
NAMES = ("part", *(o[0] for o in OBJECTS))
LABELS = ("cylinder", *NAMES[1:])
SEEN, NOVEL = range(6), range(6, 8)
SPAN = np.array([.036, .025])
PICK = .0055


def actors():
    return Actor(9, 7), Actor(12, 3)


def cases(seed, shapes, repeats):
    rng = np.random.default_rng(seed)
    return [(i, rng.uniform(-PICK, PICK, 2), TARGET + rng.uniform(-SPAN, SPAN))
            for _ in range(repeats) for i in shapes]


class Task:
    def __init__(self):
        self.trial = Trial(build(OBJECTS, camera=True), NAMES)
        self.camera = RGBGoal(self.trial.model)
        self.window = None

    def inset(self, snap, worst):
        """Project bearing contacts onto horizontal and vertical planes, in world axes."""
        import cv2
        panel = np.full((408, 320, 3), [18, 25, 33], dtype=np.uint8)
        panel[:192, 32:288] = self.camera.last_rgb
        def label(text, x, y):
            cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .46,
                        (225, 236, 248), 1, cv2.LINE_AA)
        label("RGB at start", 40, 20)
        label("Contact positions relative to object", 14, 215)
        origin = self.trial.data.xpos[self.trial.model.geom_bodyid[self.trial.object]]
        for x, axis, name in [(80, 1, "XY top"), (240, 2, "XZ side")]:
            label(name, x-30, 238)
            center = np.array([x, 320])
            for r in (20, 40, 60):
                cv2.circle(panel, center, r, (50, 65, 80))
            cv2.drawMarker(panel, center, (175, 190, 202), markerSize=9)
            for point, normal, link, force in snap.points:
                color = (33, 242, 255) if link == "thumb" else (255, 227, 31)
                if worst > MAX_OVERLAP:
                    color = (255, 38, 25)
                p = center + np.rint((point-origin)[[0, axis]]*[2000, -2000]).astype(int)
                tip = p + np.rint(normal[[0, axis]]*[19, -19]).astype(int)
                cv2.arrowedLine(panel, p, tip, color, 2, tipLength=.35)
                cv2.circle(panel, p, 5, color, -1, cv2.LINE_AA)
        label("Ring spacing 10 mm", 82, 400)
        self.window.set_images((mj.MjrRect(12, 12, 320, 408), panel))

    def draw(self, phase, snap, worst):
        w = self.window
        if not w.is_running():
            return True
        self.last = snap, worst
        paint_contacts(w, snap, worst)
        if hasattr(self, "payload_overlay"):
            with w.lock():
                self.payload_overlay(w.user_scn)
        self.inset(snap, worst)
        w.set_texts((None, None,
                     chr(10).join([self.title, "Phase", "RGB target XY (mm)", "Contact points",
                                   "Opposed", "Peak overlap", "Cyan thumb / yellow fingers / red violation"]),
                     chr(10).join(["", phase, "%.1f   %.1f" % tuple(self.goal*1000),
                                   str(len(snap.points)), "yes" if snap.opposed else "no",
                                   f"{worst*1000:.3f} / {MAX_OVERLAP*1000:.1f} mm"])))
        w.sync()
        time.sleep(.018)
        return True

    def episode(self, policy, case, rng=None, sigma=0., title=None):
        i, spawn, target = case
        t = self.trial
        t.model.site("goal").pos[:2] = target
        t.setup(TEST_PICK + [0, 0, .156], TEST_OPEN, body=NAMES[i], offset=spawn)
        self.goal = self.camera.locate(t.data)
        show = title and self.window and self.window.is_running()
        if show:
            self.title = f"{title} | {LABELS[i]}"
        feature = np.eye(6)[i if i < 6 else OBJECTS[i-1][4]]
        action, decision = policy[0].act(np.r_[1., spawn/PICK, feature], rng, sigma)
        decisions = [decision]
        delta = action * [.016, .014, .019, .55, .60, .44, .48]
        height = .025 if not i else OBJECTS[i-1][3]
        width = .026 if not i else OBJECTS[i-1][2][0]
        pick = TEST_PICK + np.r_[.85*spawn, .65*(height-.025)] + delta[:3]
        pick[0] -= .5*(width-.026)
        closed = TEST_CLOSED.copy()
        closed[:3] += delta[3:6]
        closed[[4, 5, 7, 9]] += delta[6]
        closed = np.clip(closed, *t.model.actuator_ctrlrange.T)

        def placement(lifted):
            offset = self.goal - TARGET
            state = np.clip((lifted - [0, 0, .14])/.06, -1, 1)
            obs = np.r_[1., offset/SPAN, state, feature]
            move, decision = policy[1].act(obs, rng, sigma)
            decisions.append(decision)
            return np.r_[self.goal - lifted[:2] + .025*move[:2], 0.], .026 + .025*move[2]

        row = t.run(pick, closed, body=NAMES[i], offset=spawn, target=target,
                    placement=placement, tolerance=.033, draw=self.draw if show else None)
        row.update(shape=LABELS[i], rgb_error_mm=float(np.linalg.norm(self.goal-target)*1000),
                   target_mm=(target*1000).tolist(), rgb_mm=(self.goal*1000).tolist())
        if show:
            for _ in range(26):
                self.draw("PASS" if row["passed"] else "FAIL - "+row["reason"], *self.last)
        return row, decisions


def evaluate(task, policy, tests):
    rows = [task.episode(policy, case)[0] for case in tests]
    counts = {s: sum(r["passed"] for r in rows if r["shape"] == s)
              for s in dict.fromkeys(r["shape"] for r in rows)}
    return dict(passed=sum(counts.values()), total=len(rows), by_shape=counts,
                reward=float(np.mean([r["reward"] for r in rows])),
                worst_rgb_mm=max(r["rgb_error_mm"] for r in rows), rows=rows)


def train(task, policy, args):
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    validation = cases(args.seed+100, SEEN, 2)
    best = None
    with (DIRECTORY/"progress.csv").open("w", newline="") as file:
        for start in range(0, args.episodes, 24):
            batch = []
            sigma = .17 - .09*start/args.episodes
            for j, case in enumerate(cases(args.seed+start, SEEN, 4)):
                n = start+j+1
                title = f"TRAIN PPO {n}/{args.episodes}" if (n-1)%args.watch_every == 0 else None
                row, decisions = task.episode(policy, case, rng, sigma, title)
                batch.append((row["reward"], decisions))
                if n == 1:
                    writer = csv.DictWriter(file, ["episode", "placement_error_mm", *[k for k in row if k!="placement_error_mm"]])
                    writer.writeheader()
                writer.writerow(dict(episode=n, **row))
                file.flush()
            for i, actor in enumerate(policy):
                samples = [(reward, d[i]) for reward, d in batch if len(d)>i]
                if samples:
                    returns, decisions = zip(*samples)
                    actor.update(decisions, np.asarray(returns), sigma)
            val = evaluate(task, policy, validation)
            score = val["passed"], val["reward"]
            if best is None or score > best:
                save(policy, DIRECTORY)
                best, selected = score, start+24
            print(start+24, "validation", score, val["by_shape"], "selected", selected, flush=True)
    load(policy, DIRECTORY)
    report = dict(seed=args.seed, episodes=args.episodes, selected=selected)
    for name, shapes in [("seen", SEEN), ("novel", NOVEL)]:
        tests = cases(args.seed+200+shapes.start, shapes, 5)
        for prefix, p in [("baseline_", actors()), ("trained_", policy)]:
            result = evaluate(task, p, tests)
            report[prefix+name] = result
            print(prefix+name, {k:v for k,v in result.items() if k!="rows"}, flush=True)
    (DIRECTORY/"evaluation.json").write_text(json.dumps(report, indent=2))


def replay_training(task):
    """Re-simulate a fixed stride of noisy PPO rollouts, including failures."""
    path = DIRECTORY/"refined"/"rollouts.jsonl"
    with path.open() as file:
        rows = [r for r in map(json.loads, file) if r["stage"].startswith("ppo-")]
    for row in rows[::37]:
        if not task.window.is_running():
            break
        policy = actors()
        for actor, sample in zip(policy, row["samples"]):
            actor.weights[0] = sample
        case = LABELS.index(row["shape"]), np.array(row["spawn"]), np.array(row["target_mm"])/1000
        result, _ = task.episode(policy, case, title="TRAIN REPLAY "+row["stage"])
        if result["passed"] != row["passed"]:
            print("Replay outcome differs from recorded trial", row["seed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=216)
    parser.add_argument("--watch-every", type=int, default=19)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--refined", action="store_true", help="play the second experiment")
    parser.add_argument("--focused", action="store_true", help="play the third experiment")
    parser.add_argument("--training-replay", action="store_true", help="show sampled second-run PPO trials")
    args = parser.parse_args()
    if args.episodes <= 0 or args.episodes%24 or args.watch_every < 1:
        parser.error("episodes must be a positive multiple of 24 and watch-every positive")
    task, policy = Task(), actors()
    try:
        context = nullcontext()
        if not args.headless:
            from mujoco import viewer
            context = viewer.launch_passive(task.trial.model, task.trial.data,
                                            show_left_ui=False, show_right_ui=False)
        with context as w:
            task.window = w
            if w:
                w.opt.geomgroup[3] = 0
                w.opt.sitegroup[4] = 1
                w.cam.lookat[:] = [-.005, .056, .115]
                w.cam.distance, w.cam.azimuth, w.cam.elevation = .50, 155, -22
            if args.training_replay:
                if not w:
                    parser.error("training replay needs a window")
                replay_training(task)
                return
            if args.focused:
                load(policy, DIRECTORY/"focused")
            elif args.refined:
                load(policy, DIRECTORY/"refined")
            elif args.play:
                load(policy, DIRECTORY)
            else:
                train(task, policy, args)
            index = 0
            while w and w.is_running():
                for case in cases(args.seed+500+index, range(8), 1):
                    if not w.is_running():
                        break
                    title = "FOCUSED" if args.focused else "REFINED" if args.refined else "REPLAY"
                    task.episode(policy, case, title=title if case[0]<6 else title+" unseen")
                index += 1
    finally:
        task.camera.close()


if __name__ == "__main__":
    main()
