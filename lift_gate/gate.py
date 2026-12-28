from assess import *
import assess
class Gate:
 def __init__(self,e,rule):
    self.e=e;self.rule=rule;self.buf=[];self.steps=[];self.action=0;self.delay=0;self.stable=False;self.future=None;self.score=[];self.started=False;self.time=[];self.maxforce=0
 def observe(self,label,last,d):
    tr=self.e.trial
    rel=1000*d.xmat[tr.wrist].reshape(3,3).T@(d.xpos[tr.model.geom_bodyid[tr.object]]-d.xpos[tr.wrist])
    f=[0.]*6
    for p in last.points:f[['thumb','index','middle','ring','pinky','palm'].index(p[2])]+=p[3]
    self.buf.append([*rel,*f,int(last.opposed),last.upward,sum(f)])
    if label=='Wait':self.maxforce=max(self.maxforce,sum(f))
    if len(self.buf)==80:
        a=np.array(self.buf);self.buf=[]
        x=[]
        for z in [a[:40],a[40:]]:
            x.extend([*(z[-1,:3]-z[0,:3]),*np.log1p(z[:,3:9].mean(0)),z[:,9].mean(),z[:,10].mean(),np.log1p(z[:,11].max()),(z[:,11]>0).mean()])
        if label=='Lift':self.future=x
        else:self.steps.append(x)
 def wait(self):
    if self.delay>=160:return False
    if callable(self.rule):
        start=time.perf_counter_ns()
        self.action,s=self.rule(self.steps);self.score.append(s)
        self.time.append((time.perf_counter_ns()-start)/1e6)
    else:self.action=self.rule
    if [0,80,160,160,160][self.action]<=self.delay:return False
    self.delay+=80
    return True
 def apply(self,label,k,d):
    if label=='Lift':self.started=True
    if self.action<3 or self.delay<160 or label not in ('Lift','Wait'):return
    frac=(k+1)/80 if label=='Wait' else max(0.,1-k/160)
    for j in ([7,9] if self.action==3 else [4,5]):
        d.ctrl[j]=min(d.ctrl[j]+.018*frac,self.e.trial.model.actuator_ctrlrange[j,1])
    d.ctrl[2]=min(d.ctrl[2]+.006*frac,self.e.trial.model.actuator_ctrlrange[2,1])
def execute(task,name,rule,title=None):
    e=lab.setup(task[0]);g=e.trial.gate=Gate(e,rule)
    planner=assess.nets[name];planner.active=5
    r,_=episode(task,planner,title)
    return dict(name=name,action=g.action,delay=g.delay,steps=g.steps,score=g.score,gate_ms=g.time,started=g.started,stable=int(g.stable),future=g.future,wait_peak=g.maxforce,**{k:r[k] for k in ['i','k','j','shape','ok','reason','peak','phase','slip','error','time','peakN','risk']})
def train_run(job):
    i,k,j,s,m,a=job
    return execute((i,k,j),f'multi_{m}_{s}',a)
if __name__=='__main__':
    jobs=[(i,k,j,SEEDS[(k+i+j)%3],['MLP','JEPA'][(k+i+j)%2],a) for k in range(9) for i in [37,38,39,40,33,34] for j in ([3,19,15] if i>=37 else [3]) for a in range(5)]
    with mp.get_context('spawn').Pool(11,initializer=assess.init) as pool,open('train.jsonl','w') as f:
        for n,r in enumerate(pool.imap(train_run,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if n%10==0:status(f'Lift readiness data {n}/{len(jobs)} | cyan thumb / yellow fingers')
