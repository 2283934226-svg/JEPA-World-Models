from physics import Physics
from rollout import *
SCALE=np.array([.025,.035,.18,.15])
def explore(seed):
    rng=np.random.default_rng(seed)
    return lambda states:rng.uniform(-1,1,4)
class Guard:
 def __init__(self,e,predict=None):
    self.mode='manual' if predict is None else 'frozen' if predict=='off' else 'idm'
    self.e=e;self.predict=predict if callable(predict) else None;self.x=[];self.trace=[];self.u=np.zeros(4);self.goal=self.u.copy();self.pred=0.;self.timing=[]
 def update(self,label,k,last,d):
    self.phase=label
    if label not in ('Lift','Carry','Lower'):return
    e=self.e;tr=e.trial
    t=k+dict(Lift=0,Carry=640,Lower=1540)[label]
    if t<1540 and t%80==0:
        rel=1000*d.xmat[tr.wrist].reshape(3,3).T@(d.xpos[tr.model.geom_bodyid[tr.object]]-d.xpos[tr.wrist])
        if not t:self.anchor=rel.copy();self.prev=rel.copy()
        f=np.zeros(6)
        for p in last.points:f[['thumb','index','middle','ring','pinky','palm'].index(p[2])]+=p[3]
        item=no.ALL_ITEMS[e.obj]
        x=np.r_[rel-self.anchor,rel-self.prev,np.log1p(f),last.upward,last.opposed,len(last.points),t/1540,label=='Carry',d.qpos[e.links],d.qpos[e.adr],d.qpos[e.pitch],item[2],item[3],self.u/SCALE]
        self.prev=rel.copy();self.x.append(x)
        if self.predict and t<1520:
            start=time.perf_counter_ns()
            v=self.predict(self.x)
            self.timing.append((time.perf_counter_ns()-start)*1e-6)
            self.pred=float(np.linalg.norm(v))
            self.goal=np.clip(v,-1,1)*SCALE
            if e.physics.active>=4:self.goal*=.25
        self.trace.append([t,*x[:3],float(f.sum()),self.pred,*self.goal])
    if not self.predict:return
    if t>=1520:self.goal[:]=0
    self.u+=(self.goal-self.u)*.035
    if t>=1740:return
    for idx,w in [(0,.7),(2,1.),(4,1.),(5,1.),(7,.82),(9,.68)]:
        lo,hi=tr.model.actuator_ctrlrange[idx]
        d.ctrl[idx]=min(hi,max(lo,d.ctrl[idx]+w*self.u[int(idx>=4)]))
    for idx,v in zip([e.dof,e.pd],self.u[2:]):
        d.qfrc_applied[idx]=min(1.2,max(-1.2,d.qfrc_applied[idx]+v))
def episode(task,predict=None,title=None):
    i,k,j=task
    e=lab.setup(i);e.guard=Guard(e,predict)
    e.physics=Physics(e,getattr(predict,"active",False));e.trial.monitor_physics=e.physics.observe
    r=play(task,title);g=e.guard
    r.pop('future');r.update(trace=g.trace,ms=g.timing,**e.physics.metrics())
    return r,np.array(g.x)
def sample(z):
    n,task=z
    r,x=episode(task,explore(38990+n))
    return x,np.array([row[6:] for row in r['trace']])/SCALE if len(x) else []
if __name__=='__main__':
    jobs=[(i,k,j) for k in range(9) for i in [37,38,39,40,33,34,35,36] for j in [1,3,7,15,19]]
    jobs+=[(i,k,j) for k in range(9) for i in range(37,41) for j in (3,19,15)]
    xx=[];ids=[];aa=[]
    with mp.get_context('spawn').Pool(11,initializer=lab.init) as pool:
        for n,(x,a) in enumerate(pool.imap(sample,enumerate(jobs))):
            if len(x):xx.extend(x);aa.extend(a);ids.extend([n]*len(x))
            if n%12==11:status(f'IDM exploration {n+1}/{len(jobs)} | Cyan thumb / yellow fingers / red overlap')
    np.savez_compressed('samples.npz',x=xx,ids=ids,a=aa,jobs=jobs)
