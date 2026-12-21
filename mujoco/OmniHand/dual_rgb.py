"""RGB pickup and drop localization with per-object grasp yaw and PPO offsets."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS"):
    os.environ[key] = "1"
from train_checked import (Task, Trial, build, RGBGoal, TEST_OPEN, TEST_PICK, TEST_CLOSED,
                           cases, DIRECTORY, OBJECTS, KIND, mj, np, Actor, json)
from train_camera import EXTRA
import cv2

ITEMS = (("part",KIND.mjGEOM_CYLINDER,[.025915,.025,0],.025,0),*OBJECTS,EXTRA[3],
         ("small_cube",KIND.mjGEOM_BOX,[.020]*3,.020,1),
         ("flat_oval",KIND.mjGEOM_ELLIPSOID,[.029,.022,.020],.020,5),
         ("medium_cylinder",KIND.mjGEOM_CYLINDER,[.028,.024,0],.024,0),
         ("new_cube",KIND.mjGEOM_BOX,[.022]*3,.022,1),
         ("new_cylinder",KIND.mjGEOM_CYLINDER,[.030,.023,0],.023,6))
NAMES = tuple(o[0] for o in ITEMS)
LABELS = ("cylinder", *NAMES[1:])
OUT = DIRECTORY/"dual_rgb"
TRAIN = range(12)
WIDE = 6


def previous():
    with np.load(DIRECTORY/"focused"/"policy.npz") as f:
        weights = np.column_stack([f["grasp"][-6:],f["place"][-6:],np.zeros(6)])
    return np.stack([weights[i if i<6 else row[4] if row[4]<6 else 0] for i,row in enumerate(ITEMS)])


class Dual(Task):
    def __init__(self):
        model = build(ITEMS[1:],camera=True)
        model.cam_pos[model.camera("goal_camera").id] = [0.,0.,.52]
        self.trial = Trial(model,NAMES)
        self.camera = RGBGoal(model)
        self.window = None
        self.xyz = [model.joint(f"wrist_{a}_preview").id for a in "xyz"]

    def scan(self, i, spawn, goal):
        t = self.trial
        t.model.site("goal").pos[:2] = goal
        t.setup([-.19,0,.32],TEST_OPEN,body=NAMES[i],offset=spawn)
        c = self.camera
        self.goal = c.locate(t.data)
        rgb = c.last_rgb
        r,g,b = rgb.astype(np.int16).transpose(2,0,1)
        y,x = np.nonzero((r-b>60)&(g-b>15)&(r>100))
        if len(x)<35:
            raise RuntimeError("No orange pickup object in image")
        px,py = x.mean()+.5,y.mean()+.5
        origin = t.data.cam_xpos[c.index]
        ray = t.data.cam_xmat[c.index].reshape(3,3) @ np.array(
            [(px-c.width/2)/c.focal,(c.height/2-py)/c.focal,-1])
        # Optical axis passes through the pickup stand. Use catalog height for perspective.
        top = .035+2*ITEMS[i][3]
        self.pickup = (origin+ray*((top-origin[2])/ray[2]))[:2]
        if self.window:
            cv2.drawMarker(rgb,(int(px),int(py)),(255,40,30),cv2.MARKER_CROSS,13,2)
            uv = (self.goal-origin[:2])*[1,-1]*c.focal/(origin[2]-.002)
            cv2.drawMarker(rgb,tuple(np.rint(uv+[127.5,95.5]).astype(int)),(80,255,60),cv2.MARKER_CROSS,12,2)

    def run(self, job, title=None):
        case, params = job
        i,spawn,target = case
        self.align(params)
        self.scan(i,spawn,target)
        return self.execute(case,params,i,title)

    def align(self,params):
        t = self.trial
        angle = np.deg2rad(params[10])
        c,s = np.cos(angle),np.sin(angle)
        rotation = np.array([[c,-s],[s,c]])
        # Rotate the whole hand. Keep all slide axes in world coordinates.
        t.model.body_quat[t.wrist] = [0,np.cos(angle/2),np.sin(angle/2),0]
        t.model.jnt_axis[self.xyz] = [[c,s,0],[s,-c,0],[0,0,-1]]
        return rotation

    def execute(self,case,params,profile,title):
        # The scene index addresses the simulated body only. The controller uses profile.
        i,spawn,target = case
        t = self.trial
        rotation = self.align(params)
        if title:
            self.title = f"{title} | {LABELS[profile]} | yaw {params[10]:+.0f} deg | RGB pick {self.pickup[0]*1000:.1f},{self.pickup[1]*1000:.1f} mm"
        a = np.tanh(params[:10])
        delta = a[:7]*[.016,.014,.019,.55,.60,.44,.48]
        pick = TEST_PICK + delta[:3]
        pick[0] -= .5*((ITEMS[profile][2][0] if profile else .026)-.026)
        pick[2] += .65*(ITEMS[profile][3]-.025)
        pick[:2] = rotation @ pick[:2]+.85*self.pickup
        approach = None
        self.soft_land = False
        if len(params)>11:
            pick,approach = self.orient(pick,rotation,params,profile)
        closed = TEST_CLOSED.copy()
        closed[:3] += delta[3:6]
        closed[[4,5,7,9]] += delta[6]
        if len(params)==21:
            closed[:3] = params[17:20]
            closed[[4,5,7,9]] = params[20]
        closed = np.clip(closed,*t.model.actuator_ctrlrange.T)
        def place(lifted):
            return np.r_[self.goal-lifted[:2]+rotation @ (.025*a[7:9]),0.], .026+.025*a[9]
        row = t.run(pick,closed,body=t.objects[i],offset=spawn,target=target,placement=place,
                    tolerance=.033,draw=self.draw if title else None,approach=approach,
                    soft_land=getattr(self,"soft_land",False))
        row.update(shape=LABELS[i],spawn=spawn.tolist(),target=target.tolist(),params=params.tolist(),
                   pick_error_mm=float(np.linalg.norm(self.pickup-spawn)*1000),
                   goal_error_mm=float(np.linalg.norm(self.goal-target)*1000))
        if title:
            for _ in range(18):
                self.draw("PASS" if row["passed"] else "FAIL - "+row["reason"],*self.last)
        return row


def initialize():
    global sim
    sim = Dual()


def rollout(job):
    return sim.run(job)


def train(task,pool):
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(1703)
    best = previous()
    scores = [(-1,-100.)]*12
    validation = cases(1704,TRAIN,5)
    history = []
    log = (OUT/"rollouts.jsonl").open("w")

    def batch(stage,jobs,show=None):
        if show is not None and task.window and task.window.is_running():
            result = pool.map_async(rollout,jobs[:show]+jobs[show+1:],chunksize=1)
            sample = task.run(jobs[show],"TRAIN "+stage)
            rows = result.get()
            rows.insert(show,sample)
        else:
            rows = pool.map(rollout,jobs,chunksize=1)
        for r in rows:
            r["stage"] = stage
            log.write(json.dumps(r)+"\n")
        log.flush()
        print(stage, sum(r["passed"] for r in rows),"/",len(rows),flush=True)
        return rows

    def select(stage,proposals,indices):
        tests = [c for c in validation if c[0] in indices]
        jobs = [(c,p[c[0]]) for p in proposals for c in tests]
        rows = batch("val-"+stage,jobs)
        for j,p in enumerate(proposals):
            group = rows[j*len(tests):(j+1)*len(tests)]
            for k,i in enumerate(indices):
                subset = group[k::len(indices)]
                score = sum(r["passed"] for r in subset),float(np.mean([r["reward"] for r in subset]))
                if score>scores[i]:
                    best[i],scores[i] = p[i],score
        history.append((stage,scores.copy()))
        np.save(OUT/"policy.npy",best)
        print("selected", [s[0] for s in scores],"wide yaw",best[6,10],flush=True)

    select("start",[best.copy()],TRAIN)
    for epoch in range(5):
        shapes = [6] if epoch in (0,2,4) else list(TRAIN)
        proposals = [best.copy() for _ in range(3)]
        all_jobs = []
        for i in shapes:
            count = 96 if i==6 else 12
            draws = rng.normal(best[i,:10],np.array([.52,.45,.5,.5,.35,.38,.3,.45,.45,.5])*(.84**epoch),(count,10))
            angles = rng.choice([-60,-35,-15,0,15,35,60],count).astype(float)
            angles[::3] = best[i,10]
            params = np.column_stack([draws,angles])
            tests = cases(2000+epoch*40+i,[i],count)
            all_jobs.extend(zip(tests,params))
        show = (1 if len(shapes)==1 else (8 if epoch==1 else 10)*12+84)
        rows = batch(f"search-{epoch}",all_jobs,show)
        for i in shapes:
            elite = sorted((r for r in rows if r["shape"]==LABELS[i]),key=lambda r:r["reward"],reverse=True)
            for p,r in zip(proposals,elite):
                p[i] = r["params"]
        select(f"search-{epoch}",proposals,shapes)
    for epoch in range(4):
        sigma = .13-.02*epoch
        jobs,decisions = [],[]
        for i in TRAIN:
            actor = Actor(1,10)
            actor.weights[0] = best[i,:10]
            for c in cases(3000+epoch*40+i,[i],48 if i==6 else 12):
                _,decision = actor.act(np.ones(1),rng,sigma)
                jobs.append((c,np.r_[decision[1],best[i,10]]))
                decisions.append(decision)
        rows = batch(f"PPO-{epoch}",jobs,[73,120,150,80][epoch])
        candidate = best.copy()
        for i in TRAIN:
            idx = [j for j,(case,p) in enumerate(jobs) if case[0]==i]
            actor = Actor(1,10)
            actor.weights[0] = best[i,:10]
            actor.update([decisions[j] for j in idx],np.array([rows[j]["reward"] for j in idx]),sigma)
            candidate[i,:10] = actor.weights[0]
        select(f"PPO-{epoch}",[candidate],TRAIN)
    best[12:]=best[[9,6]]
    np.save(OUT/"policy.npy",best)
    report = dict(validation=history,repeats=12,seed=4790)
    tests = cases(4790,range(14),12)
    for stage,p in [("baseline",previous()),("trained",best)]:
        rows = batch(stage,[(c,p[c[0]]) for c in tests])
        counts = {s:sum(r["passed"] for r in rows if r["shape"]==s) for s in LABELS}
        report[stage] = dict(counts=counts,passed=sum(counts.values()),
                             pick_max_mm=max(r["pick_error_mm"] for r in rows),
                             goal_max_mm=max(r["goal_error_mm"] for r in rows))
        print(report[stage],flush=True)
    log.close()
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2))


def replay_samples(task,wide=False):
    """Re-run the same noisy actions as the live samples, including failed grasps."""
    samples = {"search-0":1,"search-1":180,"search-2":1,"search-3":204,"search-4":1,
               "PPO-0":73,"PPO-1":120,"PPO-2":150,"PPO-3":80}
    with (OUT/"rollouts.jsonl").open() as stream:
        for r in map(json.loads,stream):
            stage = r["stage"]
            if stage not in samples:
                continue
            samples[stage] -= 1
            if samples[stage] != -1:
                continue
            i = LABELS.index(r["shape"])
            if wide and i!=WIDE:
                continue
            if task.window and not task.window.is_running():
                return
            case = i,np.array(r["spawn"]),np.array(r["target"])
            result = task.run((case,np.array(r["params"])),
                              "TRAIN REPLAY "+stage if task.window else None)
            if result["passed"] != r["passed"]:
                raise RuntimeError(f"Outcome mismatch in {stage}")
            print(stage,r["shape"],result["reason"],flush=True)


def main():
    import argparse
    import multiprocessing as mp
    from contextlib import nullcontext
    parser = argparse.ArgumentParser()
    parser.add_argument("--play",action="store_true")
    parser.add_argument("--training-replay",action="store_true")
    parser.add_argument("--wide",action="store_true",help="restrict playback to the wide cylinder")
    parser.add_argument("--headless",action="store_true")
    args = parser.parse_args()
    task = Dual()
    context = nullcontext()
    if not args.headless:
        from mujoco import viewer
        context = viewer.launch_passive(task.trial.model,task.trial.data,show_left_ui=False,show_right_ui=False)
    with context as w:
        task.window = w
        if w:
            w.opt.geomgroup[3]=0
            w.opt.sitegroup[4]=1
            w.cam.lookat[:]=[-.005,.056,.115]
            w.cam.distance,w.cam.azimuth,w.cam.elevation = .5,155,-22
        if args.training_replay:
            replay_samples(task,args.wide)
        elif not args.play:
            with mp.get_context("spawn").Pool(10,initializer=initialize) as pool:
                train(task,pool)
        policy = np.load(OUT/"policy.npy")
        seed = 8000
        while not args.training_replay and w and w.is_running():
            shapes = [6] if args.wide else [6,8,9,10,11,6,0,1,2,3,4,5,7,12,13]
            for case in cases(seed,shapes,1):
                if not w.is_running():
                    break
                task.run((case,policy[case[0]]),"REPLAY" if case[0]<12 else "UNSEEN")
            seed += 1
    task.camera.close()


if __name__=="__main__":
    main()
