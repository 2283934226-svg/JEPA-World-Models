"""Unknown payloads, force feedback and matched weight tests in MuJoCo."""
from complex_grasp import Complex, CompoundTrial, DIR, NAMES, json, np, mj, cases, mp
from collections import deque
import argparse

ROOT=DIR/"payload"
RADIUS=.024
DEPTH=.054
AREA=np.pi*RADIUS**2
CAPACITY=AREA*DEPTH*1e6
EMPTY=[74.,16.,56.]
LEVELS=[[74,94,114,134,154,164,169],[12,16,22],[35,56,90,120]]


def rotation(q):
    m=np.empty(9)
    mj.mju_quat2Mat(m,q)
    return m.reshape(3,3)


def shift(m,d):
    return m*(np.dot(d,d)*np.eye(3)-np.outer(d,d))


def payload_props(dry,grams,cup):
    m,center,inertia,q=dry
    total=grams*.001
    if abs(total-m)<1e-10:
        return dry
    if not cup:
        return total,center,inertia*total/m,q
    water=total-m
    h=water/(1000.*AREA)
    if not 0<h<=DEPTH:
        raise ValueError("Fill outside modeled cavity")
    fluid=np.array([0.,0.,-.025+h/2])
    combined=(m*center+water*fluid)/total
    axes=rotation(q)
    tensor=axes@np.diag(inertia)@axes.T+shift(m,center-combined)
    radial=water*(3*RADIUS**2+h**2)/12
    tensor+=np.diag([radial,radial,water*RADIUS**2/2])+shift(water,fluid-combined)
    values,vectors=np.linalg.eigh(tensor)
    if np.linalg.det(vectors)<0:
        vectors[:,0]*=-1
    quat=np.empty(4)
    mj.mju_mat2Quat(quat,vectors.ravel())
    return total,combined,values,quat


class Monitor:
    def __init__(self,body,gains,limits):
        self.body=body
        self.gains=gains
        self.limits=limits
        self.min_cos=1.
        self.loads=deque(maxlen=100)
        self.force=0.
        self.estimate=None
        self.phase=""
        self.applied=0.

    def __call__(self,label,step,steps,contact,delta,data):
        self.phase=label
        self.min_cos=min(self.min_cos,data.xmat[self.body,8])
        if label=="Lift" and step>steps-110 and contact.opposed and not contact.supported:
            self.loads.append(contact.upward)
        if label=="Carry" and step==0 and len(self.loads)>=70:
            self.estimate=max(0.,float(np.mean(self.loads)))
        if label=="Carry" and 100<=step<200 and contact.opposed and not contact.supported:
            self.loads.append(contact.upward)
            if step==199:
                self.estimate=max(0.,float(np.mean(self.loads)))
        if self.gains is None or label not in ("Lift","Carry","Lower","Touchdown","Release"):
            return
        # Only contact measurements drive the controller. Ramp out at release.
        if label=="Lift" and contact.opposed and not contact.supported:
            self.force+=.02*(min(2.,max(0.,contact.upward))-self.force)
        elif self.estimate is not None:
            self.force=min(2.,self.estimate)
        grip,thumb,z,threshold=self.gains
        load=max(0.,self.force-threshold)
        fade=1-step/steps if label=="Release" else 1.
        self.applied+=.025*(load*fade-self.applied)
        delta[2]+=z*self.applied
        for j in (4,5,7,9,2):
            change = (thumb if j==2 else grip)*self.applied
            data.ctrl[j]=min(self.limits[j,1],max(self.limits[j,0],data.ctrl[j]+change))


class WeightedTrial(CompoundTrial):
    def run(self,*args,**kwargs):
        row=super().run(*args,**kwargs)
        f=self.feedback
        tilt=float(np.rad2deg(np.arccos(np.clip(f.min_cos,-1,1))))
        row.update(peak_tilt_deg=round(tilt,3),end_phase=f.phase,
                   estimated_g=None if f.estimate is None else round(f.estimate*1000/9.81,2))
        if kwargs["body"]=="teacup":
            ml=self.fill
            # Static freeboard check. No fluid dynamics or change in mass after spilling.
            limit=np.rad2deg(np.arctan((DEPTH-ml*1e-6/AREA)/RADIUS))
            risk=bool(ml>0 and tilt>=limit)
            row.update(water_ml=ml,tilt_limit_deg=round(float(limit),3),rim_risk=risk)
            if row["passed"] and risk:
                row.update(passed=False,reason="rim risk",reward=.5)
        return row


class Weighted(Complex):
    def __init__(self):
        super().__init__()
        self.trial=WeightedTrial(self.trial.model,NAMES)
        self.dry=[]
        self.boxes=[]
        for name in NAMES[:3]:
            b=self.trial.model.body(name)
            self.dry.append((float(b.mass[0]),b.ipos.copy(),b.inertia.copy(),b.iquat.copy()))
            start=self.trial.model.body_bvhadr[b.id]
            ids=slice(start,start+self.trial.model.body_bvhnum[b.id])
            self.boxes.append((ids,self.trial.model.bvh_aabb[ids].copy()))

    def weigh(self,i,grams):
        t=self.trial
        b=t.model.body(NAMES[i])
        mass,center,inertia,quat=payload_props(self.dry[i],grams,i==0)
        b.mass[0]=mass
        b.ipos[:]=center
        b.inertia[:]=inertia
        b.iquat[:]=quat
        # MuJoCo's compiled collision bounds are in the original inertial frame.
        # Express their enclosing boxes in the new principal axes, always from dry.
        ids,boxes=self.boxes[i]
        axes=rotation(quat)
        transform=axes.T@rotation(self.dry[i][3])
        t.model.bvh_aabb[ids,:3]=boxes[:,:3]@transform.T+(self.dry[i][1]-center)@axes
        t.model.bvh_aabb[ids,3:]=boxes[:,3:]@np.abs(transform.T)
        mj.mj_setConst(t.model,t.data)
        t.fill=grams-74 if i==0 else 0.
        return b.id

    def test(self,job,title=None):
        case,grams,gains=job
        body=self.weigh(case[0],grams)
        self.trial.feedback=Monitor(body,gains,self.trial.model.actuator_ctrlrange)
        row=self.attempt(case,"final",title)
        row["mass_g"]=grams
        return row


def init():
    global task
    task=Weighted()


def run(job):
    return task.test(job)


def scenarios(seed,levels,repeats):
    return [(c,m) for i,weights in enumerate(levels) for c in cases(seed+i,[i],repeats) for m in weights]


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(10,initializer=init) as pool:
        rows=pool.map(run,[(c,m,None) for c,m in scenarios(4481,LEVELS,3)],chunksize=1)
        (ROOT/"pilot.json").write_text(json.dumps(rows))
