"""RGB-D contextual bandit over fixed OmniHand 3 grasp controllers."""
from multi_side import DIR, TOP, ORDER, TRAIN, Side, np, mp, cases, json, LABELS
from dual_rgb import NAMES, TEST_OPEN, cv2
from contextlib import nullcontext
import argparse

ROOT = DIR/"vision_angle"
SIDE = np.load(DIR/"policy.npy")
ANGLES = np.array([0,30,45,70,90])
SCALE = np.array([2.,2.,2.,.06,2.])
SEED = 89271


def features(rgb,depth,focal,origin):
    r,g,b = rgb.astype(np.int16).transpose(2,0,1)
    mask = (r-b>60)&(g-b>15)&(r>100)
    y,x = np.nonzero(mask)
    if len(x)<35:
        raise RuntimeError("Object not visible")
    # Fixed overhead view. Ignore mixed foreground/background depth at edges.
    inner = cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    z = depth[inner]
    z = z[np.isfinite(z)&(z>.30)&(z<.485)]
    if len(z)<12:
        raise RuntimeError("No valid foreground depth")
    near = np.percentile(z,2)
    w,h = np.ptp(x)+1,np.ptp(y)+1
    desc = np.array([w*near/focal*1000,h*near/focal*1000,
                     (origin[2]-near-.035)*1000,len(x)/(w*h),
                     (np.percentile(z,90)-near)*1000])
    pixel = np.array([x.mean()+.5,y.mean()+.5])
    xy = origin[:2]+(pixel-np.array(rgb.shape[1::-1])/2)*[1,-1]*near/focal
    return desc,xy,pixel


def choose(desc,model,mode,noise):
    # Soft visual assignment to reference silhouettes. No simulator label as input.
    centers,counts,totals = model
    dist = np.sum(((centers-desc)/SCALE)**2,axis=1)
    profile = int(np.argmin(dist))
    prob = np.exp(-.5*(dist-dist.min()))
    prob /= prob.sum()
    mean = (totals+.5)/(counts+1)
    scores = prob @ mean
    if mode=="train":
        scores += .6/np.sqrt(counts[profile]+.25)+noise
        if np.min(counts[profile])==0:
            scores = np.where(counts[profile]==0,noise,-np.inf)
    arm = int(np.argmax(scores)) if mode in ("train","auto") else int(mode)
    angle = int(ANGLES[arm])
    if angle==0:
        p = TOP[profile].copy()
    else:
        p = SIDE[profile].copy()
        p[11] = angle
    return profile,arm,p


class Vision(Side):
    def observe(self,case):
        i,spawn,target = case
        t,c = self.trial,self.camera
        t.model.site("goal").pos[:2] = target
        t.model.body_quat[t.wrist] = [0.,1.,0.,0.]
        t.model.jnt_axis[self.xyz] = np.diag([1.,-1.,-1.])
        t.setup([-.19,0.,.32],TEST_OPEN,body=t.objects[i],offset=spawn)
        self.goal = c.locate(t.data)
        c.renderer.enable_depth_rendering()
        try:
            c.renderer.update_scene(t.data,camera=c.index,scene_option=c.options)
            depth = c.renderer.render()
            self.last_depth = depth
        finally:
            c.renderer.disable_depth_rendering()
        origin = t.data.cam_xpos[c.index]
        desc,self.pickup,px = features(c.last_rgb,depth,c.focal,origin)
        if self.window:
            uv = (self.goal-origin[:2])*[1,-1]*c.focal/(origin[2]-.002)
            cv2.drawMarker(c.last_rgb,tuple(px.astype(int)),(255,40,30),cv2.MARKER_CROSS,13,2)
            cv2.drawMarker(c.last_rgb,tuple(np.rint(uv+[127.5,95.5]).astype(int)),(80,255,60),cv2.MARKER_CROSS,12,2)
        return desc

    def draw(self,phase,snap,worst):
        self.title = self.heading
        return super().draw(phase,snap,worst)

    def episode(self,job,title=None):
        case,model,mode,noise = job
        desc = self.observe(case)
        profile,arm,p = choose(desc,model,mode,noise)
        angle = int(ANGLES[arm])
        if title:
            self.heading = f"{title} | RGB-D: {LABELS[profile]} | {angle} deg | H {desc[2]:.1f} mm"
            if hasattr(self.window,"cam"):
                self.window.cam.azimuth = p[10]+145
        row = self.execute(case,p,profile,title)
        row.update(features=desc.tolist(),profile=profile,arm=arm,tilt=angle)
        return row


def calibrate(task):
    observations = [task.observe(c) for c in cases(81320,TRAIN,6)]
    return np.median(np.array(observations).reshape(6,len(TRAIN),-1),axis=0)


def init():
    global worker
    worker = Vision()


def run(job):
    return worker.episode(job)


def train(task,pool):
    ROOT.mkdir(exist_ok=True)
    rng = np.random.default_rng(81731)
    counts = np.zeros((12,len(ANGLES)))
    totals = np.zeros_like(counts)
    model = calibrate(task),counts,totals
    log = (ROOT/"rollouts.jsonl").open("w")

    def batch(stage,jobs,show=None):
        if show is not None and task.window and task.window.is_running():
            future = pool.map_async(run,jobs[:show]+jobs[show+1:],chunksize=1)
            shown = task.episode(jobs[show],stage)
            rows = future.get()
            rows.insert(show,shown)
        else:
            rows = pool.map(run,jobs,chunksize=1)
        for n,r in enumerate(rows):
            r.update(stage=stage,shown=n==show)
            log.write(json.dumps(r)+"\n")
        log.flush()
        print(stage,sum(r["passed"] for r in rows),len(rows),flush=True)
        return rows

    for k in range(18):
        tests = cases(82000+k,TRAIN,3)
        jobs = [(case,model,"train",rng.normal(0,.13-.005*k,len(ANGLES))) for case in tests]
        shown = (k*5+1)%12 if k%2==0 or k==17 else None
        rows = batch(f"TRAIN {k+1}/18",jobs,shown)
        for row in rows:
            key = (row["profile"],row["arm"])
            counts[key] += 1
            # Success dominates. Prefer safer contacts and smaller errors on ties.
            reward = .9*float(row["passed"])+.1*np.clip((row["reward"]+2)/5.7,0,1)
            totals[key] += reward
        np.savez(ROOT/"pending.npz",centers=model[0],counts=counts,totals=totals)
        (ROOT/"pending.npz").replace(ROOT/"policy.npz")
        print("greedy tilt",ANGLES[np.argmax((totals+.5)/(counts+1),axis=1)],flush=True)

    tests = cases(SEED,range(14),10)
    for label,mode in [("vertical",0),("horizontal",4),("auto","auto")]:
        batch(label,[(c,model,mode,None) for c in tests])
    log.close()
    summarize()


def summarize():
    with (ROOT/"rollouts.jsonl").open() as stream:
        trials = list(map(json.loads,stream))
    report = dict(seed=SEED,per_object=10,training=648,held_out=LABELS[12:])
    for label in ("vertical","horizontal","auto"):
        rows = [r for r in trials if r["stage"]==label]
        assert len(rows)==140
        counts_by_shape = {s:sum(r["passed"] for r in rows if r["shape"]==s) for s in LABELS}
        report[label] = dict(total=sum(counts_by_shape.values()),success=counts_by_shape,
                             seen=sum(counts_by_shape[s] for s in LABELS[:12]),
                             unseen=sum(counts_by_shape[s] for s in LABELS[12:]),
                             tilts={int(a):sum(r["tilt"]==int(a) for r in rows) for a in ANGLES})
        print(report[label],flush=True)
    (ROOT/"evaluation.json").write_text(json.dumps(report,indent=2))


def load():
    with np.load(ROOT/"policy.npz") as f:
        return tuple(f[k] for k in ("centers","counts","totals"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--play",action="store_true")
    parser.add_argument("--headless",action="store_true")
    args = parser.parse_args()
    task = Vision()
    context = nullcontext()
    if not args.headless:
        from mujoco import viewer
        context = viewer.launch_passive(task.trial.model,task.trial.data,show_left_ui=False,show_right_ui=False)
    with context as w:
        task.window = w
        if w:
            w.opt.geomgroup[3]=0
            w.opt.sitegroup[4]=1
            w.cam.lookat[:]=[0,.03,.085]
            w.cam.distance,w.cam.elevation = .56,-20
        if not args.play:
            with mp.get_context("spawn").Pool(10,initializer=init) as pool:
                train(task,pool)
        model = load()
        seed = 95191
        while w and w.is_running():
            for case in cases(seed,ORDER,1):
                if not w.is_running():
                    break
                task.episode((case,model,"auto",None),"AUTO")
            seed += 1
    task.camera.close()


if __name__=="__main__":
    main()
