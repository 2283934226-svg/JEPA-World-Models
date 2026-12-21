#!/usr/bin/env python3
"""Live, goal-conditioned residual PPO for the OmniHand 3 MuJoCo scene."""
import argparse
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from demo import ABOVE_DROP, CLOSED, LIFT, OPEN, PICK, SCENE, TRANSFER, move, reset
from grasp_checked import MAX_OVERLAP, GraspEvidence, contacts

TRAIN_DIR = Path(__file__).parent / "training"
SHAPES = ("cylinder", "box", "sphere")
TARGET_CENTER = np.array([0.055, 0.150])
GRASP_SCALE = np.array([0.015, 0.016, 0.016, 0.19])
PLACE_SCALE = np.array([0.049, 0.064, 0.026])
# Nominal successful poses from isolated zero-offset simulator trials.
CALIBRATED_ACTIONS = np.array([
    [0, 0, 0, 0, 0, 0, 0],
    [-0.166536, 0.212763, 0.186959, -0.039091, -0.061909, -0.556877, -0.624803],
    [0.496464, -0.189002, -0.109071, 0.855474, -0.415300, -0.275327, 0.185768],
])


class Actor:
    def __init__(self, features, actions):
        self.weights = np.zeros((features, actions))

    def act(self, observation, rng, sigma):
        mean = observation @ self.weights
        sample = mean if rng is None else mean + sigma * rng.normal(size=mean.shape)
        return np.tanh(sample), (observation, sample, mean)

    def update(self, decisions, returns, sigma):
        obs, samples, old_means = map(np.stack, zip(*decisions))
        # A fitted state-value baseline reduces the variance of the actor update.
        critic = np.linalg.solve(obs.T @ obs + np.eye(obs.shape[1]), obs.T @ returns)
        advantage = returns - obs @ critic
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        old_error = ((samples - old_means) ** 2).sum(axis=1)
        for _ in range(5):
            delta = samples - obs @ self.weights
            ratio = np.exp(np.clip((old_error - (delta ** 2).sum(axis=1)) / (2 * sigma ** 2), -12, 12))
            clipped = ((advantage > 0) & (ratio > 1.2)) | ((advantage < 0) & (ratio < 0.8))
            coefficient = np.where(clipped, 0.0, ratio * advantage)
            gradient = obs.T @ (coefficient[:, None] * delta) / (len(obs) * sigma ** 2)
            self.weights += 0.022 * gradient / max(1.0, np.linalg.norm(gradient))


class Task:
    def __init__(self, *, extra_objects=(), camera_goal=None):
        spec = mj.MjSpec.from_file(str(SCENE))
        palm = spec.body("R_palm")
        palm.mocap = True
        palm.quat = [0, 1, 0, 0]
        objects = (
            ("box", mj.mjtGeom.mjGEOM_BOX, [0.023, 0.023, 0.025], 0.025, 1),
            ("sphere", mj.mjtGeom.mjGEOM_SPHERE, [0.026, 0, 0], 0.026, 2),
            *extra_objects,
        )
        for name, kind, size, _, _ in objects:
            body = spec.worldbody.add_body(name=name)
            body.add_freejoint(name=f"{name}_free")
            body.add_geom(name=f"{name}_geom", type=kind, size=size, mass=0.055,
                          rgba=[0.98, 0.58, 0.15, 1], friction=[2.2, 0.02, 0.002], condim=4)
            spec.add_pair(geomname1=f"{name}_geom", geomname2="destination",
                          condim=6, friction=[1.3, 1.3, 0.02, 0.008, 0.008])
        visual_goal = camera_goal is not None
        color = [0.08, 0.10, 1.0, 1.0] if visual_goal else [0.35, 0.85, 0.96, 0.48]
        spec.worldbody.add_site(name="goal", type=mj.mjtGeom.mjGEOM_CYLINDER,
                                pos=[*TARGET_CENTER, 0.001], size=[0.017 if visual_goal else 0.033, 0.001, 0],
                                rgba=color, group=4)
        if visual_goal:
            spec.worldbody.add_camera(name="goal_camera", pos=[0.005, 0.065, 0.52], fovy=47)
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        self.bodies = ("part", *(item[0] for item in objects))
        self.heights = (0.025, *(item[3] for item in objects))
        self.families = (0, *(item[4] for item in objects))
        self.camera_goal = camera_goal(self.model) if visual_goal else None
        self.goal_estimate = None
        self.goal_error_m = None
        self.support = self.model.geom("destination").id
        self.hand = {i: self.model.body(self.model.geom_bodyid[i]).name.split("_")[1]
                     for i in range(self.model.ngeom)
                     if self.model.body(self.model.geom_bodyid[i]).name.startswith("R_")}
        self.obstacles = {self.model.geom(name).id for name in ("pickup", "destination", "floor")}

    def episode(self, actors, scenario, rng=None, sigma=0.3, draw=None, trace=None):
        shape, offset, goal_offset = scenario
        model, data = self.model, self.data
        target = TARGET_CENTER + goal_offset
        body = self.bodies[shape]
        geom = model.geom(f"{body}_geom").id
        model.site("goal").pos[:2] = target
        reset(model, data, PICK + LIFT)
        for i, name in enumerate(self.bodies):
            joint = data.joint(f"{name}_free")
            if i == shape:
                joint.qpos[:3] = [*offset, self.heights[i]]
            else:
                joint.qpos[:3] = [4 + i, 4, -1]
        mj.mj_forward(model, data)
        if self.camera_goal is not None:
            self.goal_estimate = self.camera_goal.locate(data)
            self.goal_error_m = float(np.linalg.norm(self.goal_estimate - target))
            perceived_goal_offset = self.goal_estimate - TARGET_CENTER
        else:
            perceived_goal_offset = goal_offset
        shape_obs = np.eye(len(SHAPES))[self.families[shape]]
        obs = np.r_[1, offset / 0.012, shape_obs]
        action, grasp = actors[0].act(obs, rng, sigma)
        correction = action * GRASP_SCALE
        pick = PICK + np.r_[0.75 * offset, 0.0] + correction[:3]
        force = CLOSED.copy()
        force[[4, 5, 7, 9]] += correction[3]
        force = np.clip(force, *model.actuator_ctrlrange.T)
        evidence = GraspEvidence(float(model.body(body).mass[0] * 9.81))
        carried_steps = 0
        last_contact = None

        def phase(label, pos, control, steps, positions=None):
            if trace is not None:
                trace(label, pos.copy(), control.copy(), steps)
            if evidence.overlap > MAX_OVERLAP:
                return
            def inspect(step):
                nonlocal last_contact, carried_steps
                last_contact = contacts(model, data, geom, self.hand, self.support,
                                        hand_obstacles=self.obstacles)
                object_position = data.body(body).xpos
                airborne = label in ("Lift", "Carry") and object_position[2] > .085
                carried_steps += label == "Carry" and airborne
                evidence.observe(last_contact, object_position - data.mocap_pos[0], airborne)
                if positions is not None and step >= steps - 150:
                    positions.append(object_position.copy())
                if draw is not None and (step % 12 == 0 or evidence.overlap > MAX_OVERLAP):
                    draw(label)
                return evidence.overlap <= MAX_OVERLAP
            move(model, data, pos, control, steps, inspect)

        data.mocap_pos[0] = pick + LIFT
        phase("Approach", pick, OPEN, 170)
        phase("Close", pick, force, 250)
        phase("Lift", pick + LIFT, force, 250)
        lifted = data.body(body).xpos.copy()
        carry_obs = np.clip((lifted - np.r_[offset, 0.105]) / [0.060, 0.060, 0.07], -2, 2)
        obs = np.r_[1, perceived_goal_offset / 0.022, carry_obs, shape_obs]
        action, place = actors[1].act(obs, rng, sigma)
        shift = TRANSFER + np.r_[perceived_goal_offset, 0.0] + action * PLACE_SCALE
        phase("Carry", pick + LIFT + shift, force, 320)
        # Keep the clearance offset separate from the horizontal transfer.
        drop = pick + shift + ABOVE_DROP
        drop[2] = max(drop[2], 0.134)
        phase("Lower", drop, force, 210)
        phase("Release", drop, OPEN, 220)
        settling = []
        phase("Settle", pick + shift + LIFT, OPEN, 550, settling)
        placed = data.body(body).xpos.copy()
        error = float(np.linalg.norm(placed[:2] - target))
        stable = len(settling) == 150 and np.max(np.ptp(settling, axis=0)) < .003
        held = evidence.verified(model.opt.timestep) and carried_steps >= 315
        success = bool(held and last_contact.landed and not last_contact.points and stable and error < .043)
        score = evidence.reward(model.opt.timestep, success, require_carry=held)
        return score, score, success, (grasp, place)


class Live:
    def __init__(self, window):
        self.window = window
        self.title = ""
        window.opt.geomgroup[3] = 0
        window.cam.lookat[:] = [0.005, 0.065, 0.12]
        window.cam.distance = 0.53
        window.cam.azimuth = 135
        window.cam.elevation = -24

    def draw(self, phase):
        if self.window.is_running():
            self.window.set_texts((None, None, self.title, phase))
            self.window.sync()
            time.sleep(0.018)


def scenarios(seed, count):
    rng = np.random.default_rng(seed)
    return [(i % len(SHAPES), rng.uniform(-0.008, 0.008, 2), rng.uniform(-0.023, 0.023, 2))
            for i in range(count)]


def select_scenario(rng, index):
    shape = index % len(SHAPES)
    spread = min(1.0, 0.45 + index / 180)
    return shape, rng.uniform(-0.008, 0.008, 2) * spread, rng.uniform(-0.023, 0.023, 2) * spread


def evaluate(task, actors, cases):
    results = [task.episode(actors, case) for case in cases]
    return np.mean([r[0] for r in results]), [sum(r[2] for r in results[i::3]) for i in range(3)]


def initial_actors(calibrated):
    actors = [Actor(6, 4), Actor(9, 3)]
    if calibrated:
        actors[0].weights[3:] = np.arctanh(CALIBRATED_ACTIONS[:, :4])
        actors[1].weights[6:] = np.arctanh(CALIBRATED_ACTIONS[:, 4:])
    return actors


def save(actors, directory):
    staging = directory / "policy.tmp.npz"
    np.savez(staging, grasp=actors[0].weights, place=actors[1].weights)
    staging.replace(directory / "policy.npz")


def train(task, actors, args, live, directory):
    rng = np.random.default_rng(args.seed)
    directory.mkdir(parents=True, exist_ok=True)
    validation = scenarios(args.seed + 100, 24)
    held_out = scenarios(args.seed + 200, 60)
    best = None
    with (directory / "progress.csv").open("w", encoding="utf-8", buffering=1) as log:
        log.write("episode,train_reward,train_success,validation_reward,cylinder,box,sphere\n")
        for start in range(0, args.episodes, 24):
            count = min(24, args.episodes - start)
            sigma_start = 0.22 if args.calibrated else 0.32
            sigma = sigma_start * (1 - 0.5 * start / args.episodes)
            batch = []
            for index in range(start, start + count):
                case = select_scenario(rng, index)
                draw = None
                if live and index % args.watch_every == 0:
                    live.title = f"LIVE PPO | episode {index + 1}/{args.episodes} | {SHAPES[case[0]]}"
                    draw = live.draw
                batch.append(task.episode(actors, case, rng, sigma, draw))
                if best is None and len(batch) == 1:
                    baseline = evaluate(task, actors, validation)
                    best = (sum(baseline[1]), baseline[0])
                    save(actors, directory)
                    print(f"Baseline validation: {baseline}", flush=True)
            for i, actor in enumerate(actors):
                actor.update([r[3][i] for r in batch], np.array([r[i] for r in batch]), sigma)
            reward, successes = evaluate(task, actors, validation)
            score = sum(successes), reward
            if score > best:
                best = score
                save(actors, directory)
            train_reward = np.mean([r[0] for r in batch])
            train_success = sum(r[2] for r in batch)
            print(f"{start + count}/{args.episodes} | train {train_success}/{count} "
                  f"reward {train_reward:.2f} | validation {successes} / 8 each", flush=True)
            log.write(f"{start + count},{train_reward:.4f},{train_success},{reward:.4f},"
                      + ",".join(map(str, successes)) + "\n")
    reference = evaluate(task, initial_actors(args.calibrated), held_out)
    load(actors, directory)
    result = evaluate(task, actors, held_out)
    report = (f"Held-out, 20 each (cylinder, box, sphere)\n"
              f"Baseline: reward {reference[0]:.3f}, successes {reference[1]}\n"
              f"Selected PPO: reward {result[0]:.3f}, successes {result[1]}\n")
    print(report, flush=True)
    (directory / "evaluation.txt").write_text(report, encoding="utf-8")


def load(actors, directory):
    with np.load(directory / "policy.npz") as policy:
        actors[0].weights[:] = policy["grasp"]
        actors[1].weights[:] = policy["place"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=720)
    parser.add_argument("--watch-every", type=int, default=17)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--play", action="store_true", help="watch the saved policy")
    parser.add_argument("--calibrated", action="store_true", help="use shape-specific starting poses")
    args = parser.parse_args()
    if min(args.episodes, args.watch_every) < 1 or (args.play and args.headless):
        parser.error("positive counts required; --play needs a viewer")
    task = Task()
    directory = TRAIN_DIR / "calibrated" if args.calibrated else TRAIN_DIR
    actors = initial_actors(args.calibrated)
    if args.headless:
        train(task, actors, args, None, directory)
        return
    from mujoco import viewer
    with viewer.launch_passive(task.model, task.data, show_left_ui=False, show_right_ui=False) as window:
        live = Live(window)
        if args.play:
            load(actors, directory)
        else:
            train(task, actors, args, live, directory)
        for index, case in enumerate(scenarios(args.seed + 201, 300)):
            if not window.is_running():
                break
            live.title = f"Learned policy | trial {index + 1} | {SHAPES[case[0]]}"
            result = task.episode(actors, case, draw=live.draw)
            for _ in range(32):
                live.draw("Success" if result[2] else "Miss")


if __name__ == "__main__":
    main()
