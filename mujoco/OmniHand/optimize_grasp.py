"""Risk-aware stochastic search of camera-conditioned pickup and release offsets."""
from tune_load import FINAL, LEVELS, scenarios, np, json, mp, report
from payload import Monitor, cases, NAMES
from watch_payload import Display
from complex_grasp import DIR
from collections import Counter

OUT=FINAL/"optimized"
GAINS=json.loads((FINAL/"gains.json").read_text())
PREVIOUS=json.loads((DIR/"pinch.json").read_text())
CENTERS=np.load(DIR/"centers.npy")


def utility(r):
    # Preserve the strict evaluator. Score partial progress only with support.
    good=min(r["opposed_ms"],r["supporting_hand_ms"])/1000
    hold=min(good,1.)*np.exp(-r["max_relative_slip_mm"]/6)
    err=r.get("placement_error_mm",200.)
    cost=.35*min(2.,r["max_overlap_mm"]/.5)+.25*min(1.,r["max_relative_slip_mm"]/6)
    if r["shape"]=="teacup":
        cost+=.85*min(2.,r["peak_tilt_deg"]/3.5)
    if r["reason"]=="penetration limit":
        return -2.-cost
    return float(6*r["passed"]+hold*(1+.8*np.exp(-err/20))-cost)


class Optimized(Display):
    def shaft_y(self):
        # Fit a circular cross section in the middle of the detected barrel.
        c=self.camera
        col=round((c.width-1)/2+self.pickup[0]*c.focal/.478)
        depth=np.median(self.last_depth[:,col-3:col+4],axis=1).astype(float)
        y=(c.height*.5-.5-np.arange(c.height))*depth/c.focal*1000
        z=(.52-depth)*1000
        valid=(z>43)&(z<50)&(abs(y-self.pickup[1]*1000)<9)
        if valid.sum()<4:
            return self.pickup[1]
        # Known barrel center height above the floor. Residual sampling bias is
        # absorbed by the learned lateral offset.
        a=y[valid]
        b=a**2+(z[valid]-42.)**2
        return .0005*np.dot(a-a.mean(),b-b.mean())/np.dot(a-a.mean(),a-a.mean())

    def attempt(self,case,policy=None,title=None):
        desc=self.observe(case)
        match=int(np.argmin(np.linalg.norm((CENTERS-desc)/[10,10,8,.1,10],axis=1)))
        idx,values=PREVIOUS[match]
        p=np.array(values)
        self.trial.entry_steps=(740,620)
        if match==1 and self.adjust is not None and hasattr(self,"timing"):
            timing=self.timing
            self.trial.entry_steps=tuple(timing[:2])
            p[13]+=timing[2]*.001
            p[14]+=timing[3]*.001
            p[15]+=timing[4]*.001
            p[20]+=timing[5]
            p[7]+=timing[6]
            p[8]+=timing[7]
            self.adjust=None  # Start from the previous pinch and RGB pose.
        self.trial.release_plan=getattr(self,"release",None) if match==1 and self.adjust is not None else None
        if self.adjust is not None and match in (0,1):
            v=self.adjust[match]
            # The original wrist mapping uses 0.85 * pickup. Apply residuals
            # in the camera's XY axes after correcting that scale.
            xy=self.pickup.copy()
            if match==1:
                xy[1]=self.shaft_y()
            self.pickup=xy/.85
            a=np.deg2rad(p[10])
            p[13:15]+=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@v[:2]*.001
            p[15]+=v[2]*.001
            if match==0:
                p[3:6]+=v[3:6]
                p[6]+=v[6]
                p[12]+=v[7]
            else:
                p[17:21]+=v[3:7]
                p[9]+=v[7]
                p[7:9]+=v[8:10]
        if title:
            self.heading=title
            if hasattr(self.window,"cam"):
                self.window.cam.azimuth=p[10]+[145,105,145][match]
        row=self.execute(case,p,idx,title)
        row.update(shape=NAMES[case[0]],match=match,features=desc.tolist())
        return row

    def trial_run(self,job,title=None):
        c,m,self.adjust=job
        self.i,self.g=c[0],m
        r=self.test((c,m,GAINS),title)
        r["objective"]=utility(r)
        return r


def initialize():
    global task
    task=Optimized()


def rollout(job):
    return task.trial_run(job)


def train(pool):
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(2835)
    log=(OUT/"search.jsonl").open("w")
    def batch(stage,jobs):
        rows=pool.map(rollout,jobs,chunksize=1)
        for r,(_,_,p) in zip(rows,jobs):
            log.write(json.dumps(dict(stage=stage,adjust=p.tolist() if p is not None else None,**r))+"\n")
        log.flush()
        return rows

    best=np.zeros((2,10))
    best[0,0]=1.
    best[1,1]=-.6
    for i in range(2):
        scale=np.array([1.,.85,1.2,.047,.04,.05,.03,2.,0,0] if i==0 else
                       [1.65,.65,1.25,.065,.045,.045,.047,.4,.28,.28])
        mean=best[i].copy()
        valid=cases(2839+i,[i],8)
        weights=[169,169,164,74,169,134,169,154] if not i else [12,16,22,16,12,22,16,12]
        def validate(proposals):
            rows=batch("validation",[(c,m,p) for p in proposals for c,m in zip(valid,weights)])
            groups=[rows[j:j+8] for j in range(0,len(rows),8)]
            return [(sum(r["passed"] for r in g),float(np.mean([r["objective"] for r in g]))) for g in groups]
        score=validate([best.copy()])[0]
        for epoch in range(3 if i==0 else 5):
            n=16 if i==0 else 24
            draws=rng.normal(mean,scale,(n,10))
            draws[:n//3]=rng.normal(best[i],scale*.5,(n//3,10))
            draws[0]=best[i]
            params=np.tile(best,(n,1,1))
            params[:,i]=draws
            samples=cases(2900+i*10+epoch,[i],3)
            masses=[169,169,146] if i==0 else [12,16,22]
            rows=batch("search",[(c,m,p) for p in params for c,m in zip(samples,masses)])
            values=np.array([r["objective"] for r in rows]).reshape(n,3)
            rank=np.argsort(-(values.mean(axis=1)+.15*values.min(axis=1)))
            elite=draws[rank[:5]]
            mean=.25*mean+.75*elite.mean(axis=0)
            scale=np.maximum(scale*.65,.45*scale+.55*elite.std(axis=0))
            proposals=[params[j] for j in rank[:3]]
            scores=validate(proposals)
            for p,s in zip(proposals,scores):
                if s>score:
                    best[i]=p[i]
                    score=s
            print(NAMES[i],epoch,score, best[i],flush=True)
            np.save(OUT/"offsets.npy",best)
    log.close()
    return best


def evaluate(pool,best):
    tests=scenarios(56581,LEVELS,10)
    summary=dict(seed=56581,repeats=10)
    for mode,p in [("original",None),("optimized",best)]:
        results=pool.map(rollout,[(c,m,p) for c,m in tests],chunksize=1)
        (OUT/(mode+".json")).write_text(json.dumps(results))
        summary[mode]=report(results)
        print(mode,summary[mode],flush=True)
    (OUT/"evaluation.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    with mp.get_context("spawn").Pool(12,initializer=initialize) as pool:
        evaluate(pool,train(pool))
