from rollout import *
class Guard:
 def __init__(self,e,predict=None):
    self.e=e;self.predict=predict;self.x=[];self.trace=[];self.u=np.zeros(3);self.goal=self.u.copy();self.pred=0.;self.timing=[]
 def update(self,label,k,last,d):
    self.phase=label
    if label not in ('Lift','Carry','Lower'):return
    e=self.e;tr=e.trial
    t=k+dict(Lift=0,Carry=640,Lower=1540)[label]
    if t<1540 and t%40==0:
        rel=1000*d.xmat[tr.wrist].reshape(3,3).T@(d.xpos[tr.model.geom_bodyid[tr.object]]-d.xpos[tr.wrist])
        if not t:self.anchor=rel.copy();self.prev=rel.copy()
        f=np.zeros(6)
        for p in last.points:f[['thumb','index','middle','ring','pinky','palm'].index(p[2])]+=p[3]
        item=no.ALL_ITEMS[e.obj]
        x=np.r_[rel-self.anchor,rel-self.prev,np.log1p(f),last.upward,last.opposed,len(last.points),t/1540,label=='Carry',d.qpos[e.links],d.qpos[e.adr],d.qpos[e.pitch],item[2],item[3]]
        self.prev=rel.copy();self.x.append(x)
        if self.predict:
            start=time.perf_counter_ns()
            v=self.predict(self.x)
            self.timing.append((time.perf_counter_ns()-start)*1e-6)
            self.pred=float(np.linalg.norm(v))
            self.goal=command(v,x,f)
        self.trace.append([t,*x[:3],float(f.sum()),self.pred,*self.goal])
    if not self.predict:return
    if t>=1540:self.goal[:]=0
    self.u+=(self.goal-self.u)*.035
    if t>=1740:return
    for idx,w in [(0,.24),(2,.35),(4,1.),(5,1.),(7,.82),(9,.68)]:
        lo,hi=tr.model.actuator_ctrlrange[idx]
        d.ctrl[idx]=min(hi,max(lo,d.ctrl[idx]+w*self.u[0]))
    for idx,v in zip([e.dof,e.pd],self.u[1:]):
        d.qfrc_applied[idx]=min(1.2,max(-1.2,d.qfrc_applied[idx]+v))
def command(v,x,f):
    if f.sum()<.1:return np.zeros(3)
    gate=np.clip((np.linalg.norm(v)-.12)/.8,0,1)
    pressure=np.clip((13-f.sum())/6,0,1)
    return gate*np.array([.025*pressure,-.14*np.tanh(v[1]*2),.12*np.tanh(v[2]*2)])
def episode(task,predict=None,title=None):
    i,k,j=task
    e=lab.setup(i);e.guard=Guard(e,predict)
    r=play(task,title);g=e.guard
    r.pop('future');r.update(trace=g.trace,ms=g.timing)
    return r,np.array(g.x)
def sample(task):
    r,x=episode(task)
    return x
if __name__=='__main__':
    jobs=[(i,k,j) for k in range(9) for i in [37,38,39,40,33,34,35,36] for j in [1,3,7,15,19]]
    xx=[];ids=[]
    with mp.get_context('spawn').Pool(11,initializer=lab.init) as pool:
        for n,x in enumerate(pool.imap(sample,jobs)):
            if len(x):xx.extend(x);ids.extend([n]*len(x))
            if n%10==9:status(f'Lift / Carry | Collecting {n+1}/{len(jobs)} | Cyan thumb / Yellow fingers')
    np.savez_compressed('samples.npz',x=xx,ids=ids,jobs=jobs)
