"""Contact-checked RGB-D grasps of three compound, free-moving rigid bodies."""
from vision_angle import Vision, ROOT, load, choose, ANGLES, np, json, mp
from dual_rgb import Trial, RGBGoal, build, mj, KIND, cases, cv2
import argparse

DIR = ROOT/"complex"
NAMES = ("teacup","pen","asymmetric","part")
LABELS = ("Tea cup","Pen","Irregular block")
GOLD = [.96,.55,.11,1.]
DARK = [.21,.22,.28,1.]
LIGHT = [1.,.73,.26,1.]
BOX,CYL,CAP = KIND.mjGEOM_BOX,KIND.mjGEOM_CYLINDER,KIND.mjGEOM_CAPSULE
IDENTITY = [1.,0.,0.,0.]


def geometry(spec):
    spec.modelname = "OmniHand 3 | RGB-D | Cup, pen and irregular block"
    def add(suffix,kind,pos,size,grams,color=GOLD,quat=IDENTITY):
        name = body.name+"_"+suffix
        body.add_geom(name=name,type=kind,pos=np.array(pos)*.001,
                      size=np.array(size)*.001,mass=grams*.001,rgba=color,quat=quat,
                      friction=[.95,.007,.0005],condim=4)
        spec.add_pair(geomname1=name,geomname2="destination",condim=6,
                      friction=[1.3,1.3,.02,.008,.008])
    body = spec.worldbody.add_body(name="teacup",pos=[0,0,.064])
    body.add_freejoint(name="teacup_free")
    add("geom",CYL,[0,0,-27],[28,2,0],15)
    for k in range(20):
        a = k*np.pi/10
        add(f"wall{k}",BOX,[26*np.cos(a),26*np.sin(a),2],[2,4.46,27],2.6,
            GOLD,[np.cos(a/2),0,0,np.sin(a/2)])
    # A loop handle, open in the middle. All distances above and below in mm.
    for k in range(10):
        a = (k+.5)*np.pi/10
        add(f"loop{k}",CAP,[27+18*np.sin(a),0,2+18*np.cos(a)],[3.5,2.85,0],.7,
            LIGHT,[np.cos((a+np.pi/2)/2),0,np.sin((a+np.pi/2)/2),0])
    body = spec.worldbody.add_body(name="pen",pos=[0,0,.042])
    body.add_freejoint(name="pen_free")
    along_x = [2**-.5,0,2**-.5,0]
    add("geom",CYL,[0,0,0],[7,54,0],12,GOLD,along_x)
    add("cap",CYL,[60,0,0],[6.8,6,0],2,LIGHT,along_x)
    add("grip",CYL,[-58,0,0],[6,4,0],1,DARK,along_x)
    add("nib",CAP,[-65,0,0],[2.1,3.5,0],.5,DARK,along_x)
    add("clip",BOX,[44,0,8],[19,1.6,1.1],.5,DARK)
    body = spec.worldbody.add_body(name="asymmetric",pos=[0,0,.058])
    body.add_freejoint(name="asymmetric_free")
    add("geom",BOX,[-6,0,0],[16,24,23],36)
    add("arm",BOX,[13,-14,-6],[20,10,17],15,LIGHT)
    add("boss",CYL,[-7,10,29],[11,6,0],5,LIGHT)


class CompoundTrial(Trial):
    def run(self,*args,**kwargs):
        row = super().run(*args,**kwargs)
        if kwargs["body"]=="teacup":
            upright = self.data.body("teacup").xmat[8] > np.cos(np.deg2rad(15))
            row["upright"] = bool(upright)
            if row["passed"] and not upright:
                row.update(passed=False,reason="cup tipped",reward=1.)
        return row

    def setup(self,start,opened,*,body="part",offset=(0.,0.)):
        super().setup(start,opened,body=body,offset=offset)
        for n,name in enumerate(self.objects):
            if name!=body:
                self.data.joint(name+"_free").qpos[:3] = [4+n,4,240]
        mj.mj_forward(self.model,self.data)


class Complex(Vision):
    def __init__(self):
        model = build(camera=True,configure=geometry)
        model.cam_pos[model.camera("goal_camera").id] = [0.,0.,.52]
        self.trial = CompoundTrial(model,NAMES)
        self.camera = RGBGoal(model)
        self.window = None
        self.xyz = [model.joint(f"wrist_{a}_preview").id for a in "xyz"]
        self.model = load()

    def attempt(self,case,policy=None,title=None):
        desc = self.observe(case)
        profile,arm,p = choose(desc,self.model,"auto",None)
        if isinstance(policy,str):
            centers=np.load(DIR/"centers.npy")
            match=int(np.argmin(np.linalg.norm((centers-desc)/[10,10,8,.1,10],axis=1)))
            action_file = "pinch.json" if policy=="final" else "actions.json"
            idx,values=json.loads((DIR/action_file).read_text())[match]
            policy=idx,np.asarray(values)
        if policy is not None:
            profile,p = policy
        angle = 0 if len(p)==11 else int(p[11])
        if title:
            self.heading = f"{title} | {LABELS[case[0]]} | RGB-D | {angle} deg"
            if hasattr(self.window,"cam"):
                self.window.cam.azimuth = p[10]+145
        row = self.execute(case,p,profile,title)
        row.update(shape=NAMES[case[0]],features=desc.tolist(),profile=int(profile),tilt=angle)
        return row


def initialize():
    global sim
    sim = Complex()


def run(job):
    return sim.attempt(*job)


def candidates(i,rng,n):
    from vision_angle import SIDE, TOP
    for j in range(n):
        idx = int(rng.choice([[0,3,6,11],[7,9,4,10],[1,2,4,7]][i]))
        top = (j%2==0 or (i==1 and j%5!=1))
        if top:
            p = np.r_[TOP[idx],0.,0.,0.,0.,0.,1.]
            p[10] = rng.choice([90,270] if i==1 else [0,90,180,270])
            p[9] = 1.10
        else:
            p = SIDE[idx].copy()
            p[10] = rng.choice([135,180,225,270])
            p[11] = rng.choice([70,90,90])
        p[:7] += rng.normal(0,[.24,.2,.23,.36,.27,.29,.28])
        p[13:16] += rng.normal(0,[.006,.006,.006])
        if i==1:
            p[6] += .65
            p[5] += .32
            p[15] -= .015
            p[13] += .014
        yield idx,p


def fit(pool):
    DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(97603)
    refs = Complex()
    centers = np.mean([np.stack([refs.observe(c) for c in cases(97610+n,range(3),1)])
                       for n in range(4)],axis=0)
    refs.camera.close()
    np.save(DIR/"centers.npy",centers)
    valid = cases(97620,range(3),5)
    log = (DIR/"rollouts.jsonl").open("w")

    def batch(stage,jobs):
        rows = pool.map(run,jobs,chunksize=1)
        for row in rows:
            row["stage"]=stage
            log.write(json.dumps(row)+"\n")
        log.flush()
        print(stage,[sum(r["passed"] for r in rows if r["shape"]==s) for s in NAMES[:3]],flush=True)
        return rows

    def params(r):
        return r["profile"],np.array(r["params"])
    def score(group):
        return sum(r["passed"] for r in group),float(np.mean([r["reward"] for r in group]))
    initial = batch("initial",[(case,None) for case in valid])
    scores = [score(initial[i::3]) for i in range(3)]
    best = [params(initial[i]) for i in range(3)]
    for epoch in range(4):
        proposals = []
        jobs = []
        for i in range(3):
            n = [32,72,20][i]
            choices = list(candidates(i,rng,n))
            idx,base = best[i]
            if epoch and len(base)==17:
                for j in range(n//2):
                    p = base.copy()
                    p[:7] += rng.normal(0,.16,7)
                    p[13:16] += rng.normal(0,.003,3)
                    choices[j] = idx,p
            jobs.extend(zip(cases(98100+10*epoch+i,[i],n),choices))
        rows = batch(f"search-{epoch}",jobs)
        for i in range(3):
            ranked = sorted([r for r in rows if r["shape"]==NAMES[i]],key=lambda r:r["reward"],reverse=True)
            proposals.append([params(r) for r in ranked[:3]])
        check = batch(f"validation-{epoch}",[(c,proposals[c[0]][k]) for k in range(3) for c in valid])
        for i in range(3):
            for k in range(3):
                result = score(check[k*15+i:(k+1)*15:3])
                if result>scores[i]:
                    scores[i],best[i] = result,proposals[i][k]
        print("validation",scores,flush=True)
        (DIR/"pending.json").write_text(json.dumps([(int(i),p.tolist()) for i,p in best]))
        (DIR/"pending.json").replace(DIR/"actions.json")
    tests = cases(98200,range(3),12)
    report = dict(seed=98200,trials_per_object=12)
    for stage,policy in [("baseline",None),("adapted","camera")]:
        rows = batch(stage,[(case,policy) for case in tests])
        report[stage] = {s:score([r for r in rows if r["shape"]==s])[0] for s in NAMES[:3]}
    log.close()
    (DIR/"evaluation.json").write_text(json.dumps(report,indent=2))


def play():
    from mujoco import viewer
    task=Complex()
    with viewer.launch_passive(task.trial.model,task.trial.data,show_left_ui=False,show_right_ui=False) as w:
        task.window=w
        w.opt.geomgroup[3]=0
        w.opt.sitegroup[4]=1
        w.cam.lookat[:]=[0,.035,.08]
        w.cam.distance,w.cam.elevation=.56,-23
        seed=98200
        while w.is_running():
            for case in cases(seed,range(3),1):
                if not w.is_running():
                    break
                ready=(DIR/"actions.json").exists()
                mode = "final" if (DIR/"pinch.json").exists() else "camera"
                task.attempt(case,mode if ready else None,"AUTO" if ready else "BASELINE")
            seed+=1
    task.camera.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--play",action="store_true")
    if parser.parse_args().play:
        play()
    else:
        with mp.get_context("spawn").Pool(10,initializer=initialize) as pool:
            fit(pool)
