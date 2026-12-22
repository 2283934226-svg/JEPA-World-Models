import sys,json,time
sys.path.insert(1,'/home/user/mujoco/OmniHand')
from optimize_grasp import OUT,Optimized,cases,np,mp,Monitor
from watch_optimized import Movie,export
from pathlib import Path
base=json.loads((OUT/'timing.json').read_text())
params=np.load(OUT/'offsets.npy')
orig=Monitor.__call__
def capture(self,label,step,steps,c,d,data):
    orig(self,label,step,steps,c,d,data)
    if step==0 and label in ('Lift','Carry','Lower','Release','Settle'):
        b=data.body(self.body)
        if label=='Lower':self.sense=[*b.xpos,*b.xquat,c.upward,len(c.points),*data.qvel[:3],float(self.estimate or 0),*data.joint('pen_free').qvel]
        self.trace=getattr(self,'trace',[])+[[*b.xpos,*b.xquat,c.upward,len(c.points)]]
Monitor.__call__=capture
class Control:
    def execute(self,case,p,idx,title):
        dx,dy,dz,grip,lower,height,lag,slow,touch,opening=self.act
        self.trial.speed=(int(slow),int(touch))
        self.trial.elapsed=0
        p[9]+=lower
        self.trial.release_plan=(int(opening),lag,height*.001)
        return super().execute(case,p,idx,title)
class Task(Control,Optimized):pass
class Film(Control,Movie):pass
def init():
    global task
    task=Task()
def run(job,t=None):
    i,c,g,a=job
    t=task if t is None else t
    t.timing=base.copy()
    t.act=a
    for j in range(4):t.timing[2+j]+=a[j]
    t.label=f'Pen {i}'
    r=t.trial_run((c,g,params),t.label if isinstance(t,Film) else None)
    tr=t.trial
    worst=''
    if r['reason']=='penetration limit':
        con=min(tr.data.contact,key=lambda x:x.dist)
        worst='/'.join(tr.model.geom(k).name or tr.model.body(tr.model.geom_bodyid[k]).name for k in con.geom)
    return dict(sense=getattr(tr.feedback,'sense',None),elapsed=tr.elapsed,id=i,a=a,xy=t.pickup.tolist()+t.goal.tolist(),trace=getattr(tr.feedback,'trace',[]),collision=worst,**r)
def jobs(seed,n,acts):
    return [(i,c,[12,16,22][i%3],a) for i,c in enumerate(cases(seed,[1],n)) for a in acts]
def batch(pool,file,J):
    R=[]
    with open(file+'.jsonl','w') as f:
        for n,r in enumerate(pool.imap(run,J),1):
            R.append(r)
            print(json.dumps(r),file=f,flush=True)
            if n%48==0 or n==len(J):print(file,n,'/',len(J),'通过',sum(x['passed'] for x in R),flush=True)
    return R
baseact=[0.,0.,0.,0.,0.,0.,0.,750,900,530]
if __name__=='__main__':
    with mp.get_context('spawn').Pool(12,initializer=init) as pool:
        acts=[baseact]+[[0.,0.,0.,g,l,0.,0.,s,t,o] for g in [0.,-.025] for l in [-.7,0.] for s,t,o in [(460,500,300),(700,1200,780),(520,900,1050)]]
        batch(pool,'probe',jobs(931001,12,acts))
