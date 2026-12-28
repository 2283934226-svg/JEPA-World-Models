#!/usr/bin/env python3
"""Physics-only OmniHand 3 regression for collision and sustained grasp."""
import argparse
from collections import deque
from dataclasses import dataclass
import json
import time

import mujoco as mj
import numpy as np

from demo import OPEN, CLOSED, SCENE

DT = 0.001
MAX_OVERLAP = 0.0005
MIN_NORMAL_FORCE = 0.035
MAX_SLIP = 0.006
SUPPORT_HEIGHT = 0.035
TRANSFER = np.array([0., .12, 0.])
TARGET = np.array([.02, .12])
TEST_PICK = np.array([-.0393569568162, -.00200831946447, .18274988957609])
TEST_CLOSED = CLOSED.copy()
TEST_CLOSED[:3] = [.88688038906989, -1.56510209118816, .58073626504582]
TEST_CLOSED[[4, 5, 7, 9]] = .92184969679148
TEST_OPEN = OPEN.copy()
TEST_OPEN[[4, 5, 7, 9]] = 0.0


def build(extra_objects=(), *, camera=False, configure=None):
    spec = mj.MjSpec.from_file(str(SCENE))
    spec.modelname = "OmniHand 3 | contact-verified grasp"
    spec.option.timestep = DT
    spec.option.iterations = 80
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    palm = spec.body("R_palm")
    palm.pos = [0, 0, 0]
    palm.quat = [0, 1, 0, 0]
    for axis, direction in zip("xyz", np.diag([1., -1., -1.]), strict=True):
        palm.add_joint(name=f"wrist_{axis}_preview", type=mj.mjtJoint.mjJNT_SLIDE,
                       axis=direction, damping=2.0, armature=0.03)
    for body in spec.bodies:
        if body.name.startswith("R_"):
            body.gravcomp = 1.0
    platform = spec.geom("pickup")
    platform.size = [.016, .016, SUPPORT_HEIGHT / 2]
    platform.pos = [0, 0, SUPPORT_HEIGHT / 2]
    spec.body("part").pos = [0, 0, SUPPORT_HEIGHT + .025]
    part = spec.geom("part_geom")
    part.friction = [0.95, 0.007, 0.0005]
    part.rgba = [.92, .61, .16, 1.]
    for name, kind, size, height, _ in extra_objects:
        body = spec.worldbody.add_body(name=name, pos=[0, 0, SUPPORT_HEIGHT + height])
        body.add_freejoint(name=f"{name}_free")
        body.add_geom(name=f"{name}_geom", type=kind, size=size, mass=.055,
                      friction=part.friction, rgba=part.rgba, condim=4)
        spec.add_pair(geomname1=f"{name}_geom", geomname2="destination",
                      condim=6, friction=[1.3, 1.3, .02, .008, .008])
    if camera:
        spec.modelname = "OmniHand 3 | RGB PPO with checked contacts"
        spec.worldbody.add_site(name="goal", type=mj.mjtGeom.mjGEOM_CYLINDER,
                                pos=[*TARGET, .001], size=[.017, .001, 0],
                                rgba=[.08, .10, 1., 1.], group=4)
        spec.worldbody.add_camera(name="goal_camera", pos=[.005, .065, .52], fovy=47)
    if configure is not None:
        configure(spec)
    for geom in spec.geoms:
        if geom.contype and geom.conaffinity:
            geom.solref = [.003, 1.]
            geom.solimp = [.97, .995, .001, .5, 2.]
            geom.margin = 0.00015
    for pair in spec.pairs:
        pair.solref = [.003, 1.]
        pair.solimp = [.97, .995, .001, .5, 2.]
    model = spec.compile()
    # Lower finger force caps for the test. Real limits still require hardware validation.
    model.actuator_forcerange[:, 0] = np.maximum(model.actuator_forcerange[:, 0], -.28)
    model.actuator_forcerange[:, 1] = np.minimum(model.actuator_forcerange[:, 1], .28)
    return model


@dataclass
class Snapshot:
    overlap: float
    points: list
    opposed: bool
    supported: bool
    landed: bool
    upward: float


class GraspEvidence:
    """Separate real hand support from external support, slip, and ballistic motion."""

    def __init__(self, object_weight):
        self.object_weight = object_weight
        self.overlap = 0.
        self.reference = None
        self.slip = 0.
        self.airborne = self.load = self.opposed = self.external = 0
        self.contact_gap = self.max_contact_gap = 0

    def observe(self, snapshot, relative, airborne):
        self.overlap = max(self.overlap, snapshot.overlap)
        if not airborne:
            return
        self.airborne += 1
        self.external += snapshot.supported
        load = snapshot.upward > .4 * self.object_weight
        self.load += load
        self.opposed += snapshot.opposed
        self.contact_gap = 0 if load and snapshot.opposed else self.contact_gap + 1
        self.max_contact_gap = max(self.max_contact_gap, self.contact_gap)
        if self.reference is None:
            self.reference = relative.copy()
        self.slip = max(self.slip, float(np.linalg.norm(relative - self.reference)))

    def verified(self, timestep):
        return (self.overlap <= MAX_OVERLAP and self.airborne * timestep >= .35
                and not self.external and self.load >= .88 * self.airborne
                and self.opposed >= .8 * self.airborne and self.max_contact_gap * timestep <= .1
                and self.slip <= MAX_SLIP)

    def reward(self, timestep, placed, *, require_carry=True):
        if self.overlap > MAX_OVERLAP:
            return -2.0
        # Shaping rewards contact-supported transport only, never height alone.
        progress = min(1., self.opposed * timestep / .5)
        return float(0.3 * progress + float(require_carry and self.verified(timestep)) * (1.0 + 2.0 * placed))


def contacts(model, data, object_geom, hand, tray, *, hand_obstacles=(), internal=()):
    overlap, opposed, supported, landed, upward = 0., False, False, False, 0.
    points = []
    force = np.zeros(6)
    # A rigid object can have a hollow shell, handle, or other connected parts.
    owners = model.geom_bodyid
    body = owners[object_geom]
    for i, contact in enumerate(data.contact):
        first = owners[contact.geom1] == body
        if not first and owners[contact.geom2] != body:
            if (contact.geom1 in hand and contact.geom2 in hand_obstacles
                    or contact.geom2 in hand and contact.geom1 in hand_obstacles):
                overlap = max(overlap, -contact.dist)
            continue
        other = contact.geom2 if first else contact.geom1
        # A partner stick squeezed into the same bundle is part of the grasp, not
        # external support. Its contact force still helps carry the load.
        overlap = max(overlap, -contact.dist)
        if other in internal:
            if contact.efc_address >= 0:
                mj.mj_contactForce(model, data, i, force)
                if force[0] >= MIN_NORMAL_FORCE:
                    sign = -1 if first else 1
                    frame = contact.frame.reshape(3, 3)
                    upward += float((sign * (frame.T @ force[:3]))[2])
            continue
        overlap = max(overlap, -contact.dist)
        if contact.efc_address < 0:
            continue
        mj.mj_contactForce(model, data, i, force)
        if force[0] < MIN_NORMAL_FORCE:
            continue
        if other not in hand:
            supported = True
            landed |= other == tray
            continue
        sign = -1 if first else 1
        frame = contact.frame.reshape(3, 3)
        normal = sign * frame[0].copy()
        upward += float((sign * (frame.T @ force[:3]))[2])
        points.append((contact.pos.copy(), normal, hand[other], float(force[0])))
    opposed = any(a[2] != b[2] and a[1] @ b[1] < -.45
                  for i, a in enumerate(points) for b in points[i + 1:])
    return Snapshot(overlap, points, opposed, supported, landed, upward)


class Trial:
    def __init__(self, model, objects=("part",)):
        self.model = model
        self.data = mj.MjData(model)
        self.wrist = model.body("R_palm").id
        joints = [model.joint(f"wrist_{axis}_preview").id for axis in "xyz"]
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.hand = {i: model.body(model.geom_bodyid[i]).name.split("_")[1]
                     for i in range(model.ngeom)
                     if model.body(model.geom_bodyid[i]).name.startswith("R_")}
        self.object = model.geom("part_geom").id
        self.objects = objects
        self.tray = model.geom("destination").id
        self.obstacles = {model.geom(name).id for name in ("pickup", "destination", "floor")}

    def setup(self, start, opened, *, body="part", offset=(0., 0.)):
        model, data = self.model, self.data
        mj.mj_resetData(model, data)
        data.qpos[self.qpos] = start
        for i, q in enumerate(opened):
            data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] = q
        for name, q in zip(("index", "middle", "ring", "pinky"), opened[[4, 5, 7, 9]], strict=True):
            data.joint(f"R_{name}_dip_joint").qpos[:] = np.polynomial.polynomial.polyval(
                q, [0., 2.192, -1.425, .747, -.167])
        q = opened[2]
        data.joint("R_thumb_pip_joint").qpos[:] = 1.33 * q
        data.joint("R_thumb_dip_joint").qpos[:] = np.polynomial.polynomial.polyval(q, [0., 1.846, -.853, .280])
        data.ctrl[:] = opened
        for i, name in enumerate(self.objects):
            qpos = data.joint(f"{name}_free").qpos
            if name == body:
                qpos[:2] += offset
            else:
                qpos[:3] = [4. + i, 4., -1.]
        if getattr(self,'pair',False):
            a=data.joint('wide_cylinder_free').qpos
            b=data.joint('short_block_free').qpos
            b[:]=a;a[1]-=.005;b[1]+=.005
        mj.mj_forward(model, data)

    def run(self, pick=TEST_PICK, closed=TEST_CLOSED, opened=TEST_OPEN, *, draw=None,
            check_through="Settle", body="part", offset=(0., 0.), target=None,
            placement=None, tolerance=.055, approach=None, soft_land=False):
        model, data = self.model, self.data
        v=getattr(self,'variant',0)
        if v:
            opened=opened.copy();closed=closed.copy()
            idx=[4,5,7,9]
            opened[idx]=[[0,0,0,0],[.04,.02,0,0],[0,0,.03,.06],[0,.03,.03,0],[.05,0,0,.05],[0,.02,.04,.06]][v]
            closed[idx]+=np.array([[0,0,0,0],[.04,.02,-.02,-.04],[-.04,-.02,.02,.04],[-.03,.04,.04,-.03],[.03,-.02,-.02,.03],[.03,.01,-.02,-.05]][v])
            closed=np.clip(closed,*model.actuator_ctrlrange.T)
        self.contact_samples=[]
        lift = np.array([0., 0., .066])
        start = pick + (np.array([0., 0., .156]) if approach is None else approach)
        if getattr(self,"probe",None):self.probe(start,pick,opened,closed,body)
        self.setup(start, opened, body=body, offset=offset)
        object_geom = model.geom(f"{body}_geom").id
        self.object = object_geom
        part_joint = data.joint(f"{body}_free").qpos
        evidence = GraspEvidence(float(model.body(body).mass[0] * 9.81))
        internal = set()
        if self.pair:
            other=model.geom('short_block_geom').id
            internal={other}
            ev2=GraspEvidence(float(model.body('short_block').mass[0]*9.81))
            settled2=deque(maxlen=160);carry2=0
        target = TRANSFER[:2] if target is None else np.asarray(target)
        carry_above_threshold = 0
        settled = deque(maxlen=160)
        peak_height = 0.
        last = None
        feedback = getattr(self, "feedback", None)
        release_plan = getattr(self, "release_plan", None)
        approach_steps, close_steps = getattr(self, "entry_steps", (740,620))
        def phases():
            yield "Approach", pick, opened, approach_steps
            yield "Close", pick, closed, close_steps
            if hasattr(self,'gate'):
                while self.gate.wait():
                    yield "Wait",pick,closed,80
            yield "Lift", pick + lift, closed, 640
            transfer, lowering = (TRANSFER, .026) if placement is None else placement(part_joint[:3].copy())
            drop = pick + transfer - np.array([0., 0., lowering + getattr(self, "drop_bias", 0.)])
            yield "Carry", pick + lift + transfer, closed, 900
            if soft_land:
                yield "Lower", drop + [0.,0.,.020], closed, 750
                yield "Touchdown", drop, closed, 900
            else:
                yield "Lower", drop, closed, 750
            yield "Release", drop, opened, 530 if release_plan is None else release_plan[0]
            retreat = pick + lift + transfer if approach is None else drop + .55*approach
            yield "Settle", retreat, opened, 710

        self.dual=dict(both_air=0,both_contact=0,both_carry=0,offsets=[[],[]],both_placed=False)
        origin, control = start, opened
        for label, waypoint, fingers, steps in phases():
            for step in range(steps):
                u = (step + 1) / steps
                alpha = u * u * (3 - 2 * u)
                ref = origin + alpha * (waypoint - origin)
                data.ctrl[:] = control + alpha * (fingers - control)
                if label=="Close" and hasattr(self,"motion"):self.motion(step,steps,last,data,control,fingers,part_joint)
                if hasattr(self,"motion"):self.motion.early.step(label,step,steps,ref,data,part_joint)
                if label == "Release" and release_plan is not None:
                    _, lag, height = release_plan
                    # Positive lag opens the fingers before the thumb.
                    for group, delay in ((slice(0,3),max(lag,0.)),(slice(3,None),max(-lag,0.))):
                        v=max(0.,(u-delay)/(1.-delay))
                        data.ctrl[group]=control[group]+v*v*(3-2*v)*(fingers[group]-control[group])
                    ref[2]+=height*16*u*u*(1-u)*(1-u)
                delta = ref - data.qpos[self.qpos]
                if feedback is not None:
                    feedback(label,step,steps,last,delta,data)
                data.qfrc_applied[self.dofs] = np.clip(
                    1100. * delta - 18. * data.qvel[self.dofs], [-5., -5., -4.], [5., 5., 6.])
                mj.mj_step(model, data)
                last = contacts(model, data, self.object, self.hand, self.tray,
                                hand_obstacles=self.obstacles, internal=internal)
                if hasattr(self,'motion') and label in ('Approach','Close') and last.points:
                    for pt in last.points:
                        side=int(pt[2]!='thumb')
                        if self.motion.first[side] is None:self.motion.first[side]=int(round(data.time*1000))-approach_steps
                if self.pair:
                    s2=contacts(model,data,other,self.hand,self.tray,
                                hand_obstacles=self.obstacles, internal={self.object})
                    p2=data.joint('short_block_free').qpos[:3].copy()
                    flying=label in ('Lift','Carry') and p2[2]>SUPPORT_HEIGHT+.050
                    ev2.observe(s2,data.xmat[self.wrist].reshape(3,3).T@(data.xpos[model.geom_bodyid[other]]-data.xpos[self.wrist]),flying)
                    carry2+=label=='Carry' and flying
                    if label=='Settle':settled2.append(p2)
                    last.overlap=max(last.overlap,s2.overlap)
                position = part_joint[:3].copy()
                peak_height = max(peak_height, position[2])
                airborne = label in ("Lift", "Carry") and position[2] > SUPPORT_HEIGHT + .050
                evidence.observe(last, data.xmat[self.wrist].reshape(3,3).T @ (data.xpos[model.geom_bodyid[self.object]] - data.xpos[self.wrist]), airborne)
                if hasattr(self,"monitor_physics"): self.monitor_physics(label,last,evidence,airborne)
                if hasattr(self,'gate'):
                    if (label=="Close" and step>=steps-80) or label=="Wait" or (label=="Lift" and step<80):
                        self.gate.observe(label,last,data)
                    if label=="Carry" and step==steps-1:
                        self.gate.stable=bool(evidence.verified(DT) and carry_above_threshold+int(airborne)>=880)
                carry_above_threshold += label == "Carry" and airborne
                if label == "Settle":
                    settled.append(position)
                if self.pair:
                    if airborne and flying:
                        self.dual['both_air']+=1
                        self.dual['both_carry']+=int(label=='Carry')
                        self.dual['both_contact']+=int(bool(last.points and s2.points))
                    if step%20==0 and label in ('Close','Lift','Carry'):
                        for k,(snap,geom) in enumerate(((last,self.object),(s2,other))):
                            if snap.points:
                                center=data.geom_xpos[geom];axis=data.geom_xmat[geom].reshape(3,3)[:,0]
                                dist=sum(float((pt[0]-center)@axis)*pt[3] for pt in snap.points)/sum(pt[3] for pt in snap.points)
                                self.dual['offsets'][k].append([label,round(1000*dist,2)])
                    last.points.extend(s2.points)
                if step%100==0 and last.points and label in ('Close','Lift','Carry'):
                    self.contact_samples.append([label,step,[[str(pt[2]),*np.round((pt[0]-data.xpos[model.geom_bodyid[object_geom]])*1000,2).tolist(),round(pt[3],3)] for pt in last.points]])
                if draw and (self.capture(data.time) if hasattr(self,"capture") else (step % (8 if label in ("Close","Wait") or (label=="Approach" and step>=340) else 24) == 0 or last.overlap > MAX_OVERLAP)):
                    if not draw(label, last, evidence.overlap):
                        return None
                if evidence.overlap > MAX_OVERLAP:
                    self.probe_phase=label
                    return self.result(False, "penetration limit", evidence, peak_height, held=False)
                if label == "Touchdown" and last.landed:
                    waypoint[:] = ref
                    break
            origin, control = waypoint, fingers
            if label == check_through:
                break
        holds = evidence.verified(DT) and carry_above_threshold >= 880
        placement_error = None
        if check_through == "Settle":
            stable = len(settled) == settled.maxlen and np.max(np.ptp(settled, axis=0)) < .003
            placement_error = float(np.linalg.norm(settled[-1][:2] - target))
            placed = stable and last.landed and not last.points and placement_error < tolerance
        else:
            placed = True
        if self.pair:
            holds=holds and ev2.verified(DT) and carry2>=880
            placed=placed and s2.landed and len(settled2)==160 and np.max(np.ptp(settled2,axis=0))<.003 and np.linalg.norm(settled2[-1][:2]-target)<tolerance
            evidence.slip=max(evidence.slip,ev2.slip)
            self.dual.update(both_placed=bool(placed),opposed2=ev2.opposed,external2=ev2.external,error2=round(float(np.linalg.norm(settled2[-1][:2]-target))*1000,2),
                             stable1=bool(stable),landed1=bool(last.landed),points1=len(last.points),
                             stable2=bool(len(settled2)==160 and np.max(np.ptp(settled2,axis=0))<.003),
                             landed2=bool(s2.landed),dist2=round(float(np.linalg.norm(settled2[-1][:2]-target))*1000,1))
        reason = "verified" if holds and placed else "hold criteria" if not holds else "placement criteria"
        result = self.result(holds and placed, reason, evidence, peak_height, held=holds)
        if placement_error is not None:
            result["placement_error_mm"] = round(placement_error * 1000, 2)
            if holds and stable and last.landed and not last.points:
                result["reward"] += .40 * np.exp(-placement_error / tolerance)
        return result

    @staticmethod
    def result(passed, reason, evidence, peak, *, held):
        return dict(passed=bool(passed), reason=reason, max_overlap_mm=round(evidence.overlap*1000, 3),
                    peak_z_mm=round(float(peak)*1000, 1), airborne_ms=int(evidence.airborne),
                    supporting_hand_ms=int(evidence.load), opposed_ms=int(evidence.opposed),
                    longest_contact_gap_ms=int(evidence.max_contact_gap),
                    external_support_ms=int(evidence.external),
                    max_relative_slip_mm=round(evidence.slip*1000, 2),
                    reward=round(evidence.reward(DT, passed, require_carry=held), 3))


def regression():
    nominal = Trial(build()).run()
    too_close = Trial(build()).run(pick=np.array([-.020, -.011, .080]))
    without_contacts = Trial(build())
    for index in without_contacts.hand:
        without_contacts.model.geom_contype[index] = 0
        without_contacts.model.geom_conaffinity[index] = 0
    no_grasp = without_contacts.run()
    print(json.dumps({"nominal": nominal, "overlap": too_close, "no_hand_contacts": no_grasp}, indent=2))
    return (nominal["passed"] and not too_close["passed"] and too_close["reason"] == "penetration limit"
            and not no_grasp["passed"] and no_grasp["supporting_hand_ms"] == 0)


def paint_contacts(window, snapshot, worst):
    with window.lock():
        scene = window.user_scn
        scene.ngeom = 0
        for point, normal, link, force in snapshot.points:
            hue = [.13, .95, 1., 1.] if link == "thumb" else [1., .89, .12, 1.]
            if worst > MAX_OVERLAP:
                hue = [1., .15, .1, 1.]
            mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, .0024), point, np.eye(3).ravel(), hue)
            scene.ngeom += 1
            tip = point + normal * min(.022, .006 + .005 * force)
            mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_ARROW,
                            np.zeros(3), point, np.eye(3).ravel(), hue)
            mj.mjv_connector(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_ARROW, .0013, point, tip)
            scene.geoms[scene.ngeom].rgba[:] = hue
            scene.ngeom += 1


def watch():
    from mujoco import viewer

    trial = Trial(build())
    with viewer.launch_passive(trial.model, trial.data, show_left_ui=False, show_right_ui=False) as window:
        window.opt.geomgroup[3] = 0
        window.cam.lookat[:] = [-.005, .056, .115]
        window.cam.distance = .50
        window.cam.azimuth = 155
        window.cam.elevation = -18

        def draw(label, snapshot, worst):
            if not window.is_running():
                return False
            paint_contacts(window, snapshot, worst)
            window.set_texts((
                None, None,
                "OMNIHAND 3 | CONTACT VERIFIED\nPhase\nActive points\nOpposed contact\nMax overlap\nCyan: thumb / yellow: other links",
                f"\n{label}\n{len(snapshot.points)}\n{'yes' if snapshot.opposed else 'no'}"
                f"\n{worst*1000:.3f} / {MAX_OVERLAP*1000:.1f} mm",
            ))
            window.sync()
            time.sleep(.028)
            return True

        while window.is_running():
            result = trial.run(draw=draw)
            if result is None:
                return
            print(json.dumps(result), flush=True)
            for _ in range(55):
                label = "PASS: verified hold and placement" if result["passed"] else f"FAIL: {result['reason']}"
                if not draw(label, contacts(trial.model, trial.data, trial.object, trial.hand, trial.tray),
                            result["max_overlap_mm"] / 1000):
                    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify nominal and negative-control trials")
    args = parser.parse_args()
    if args.check:
        return 0 if regression() else 1
    watch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
