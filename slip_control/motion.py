import pre
from lab import *
import lab,wrist,expand
lab.menu=expand.menu
SEEDS=(2701,2702,2703)
H=40
focus=[5,8,10,29,30,31,32]
def status(s):
    print(s,flush=True);Path('status').write_text(s)
class Servo:
    def __init__(self,e,c,a,policy=None,rng=None):
        self.e=e;self.c=c;self.a=a;self.policy=policy;self.rng=rng
        self.x=[];self.u=[];self.xy=[];self.times=[];self.info=[];self.offset=np.zeros(2)
        self.first=[None,None];self.speeds=np.ones(2);self.pred=None;self.prev=None
        self.ranges=[slice(0,3),[4,5,7,9]]
        item=no.ALL_ITEMS[c[0]]
        self.static=np.r_[np.array(item[2])*30,item[3]*30,np.tanh(a[:7]),np.sin(np.deg2rad(a[10:13])),np.cos(np.deg2rad(a[10:13])),a[13:16]*50,a[17:]/[35,5,2,.04],e.variant/5]
    def __call__(self,k,n,last,data,opened,closed,joint):
        if k%H==0:
            pos=(joint[:3]-np.r_[self.c[1],.035+no.ALL_ITEMS[self.c[0]][3]])*1000
            vel=pos-self.prev if self.prev is not None else np.zeros(3)
            self.prev=pos.copy()
            f=np.zeros(2)
            for p in last.points if last else []:f[int(p[2]!='thumb')]+=p[3]
            e=self.e
            x=np.r_[pos/10,vel/5,np.log1p(f),k/n,self.offset/50,data.qpos[e.links],data.qpos[e.adr],data.qpos[e.pitch],self.static]
            self.x.append(x);self.xy.append(pos)
            if k<600:
                # Reach the nominal fully closed target by 620 ms without a final jump.
                cap=min(54.,(n-k-H)*.45)
                opts=np.clip(self.offset+np.array([[0,0],[-16,16],[16,-16],[-16,-16],[12,12],[-16,0],[0,-16],[0,16],[16,0]]),-cap,cap)
                if self.rng is not None:
                    idx=int(self.rng.integers(len(opts)))
                elif self.policy is not None:
                    tic=time.perf_counter_ns()
                    idx,self.pred=self.policy(x,(opts-self.offset)/H,f,k)
                    self.times.append((time.perf_counter_ns()-tic)/1e6)
                else:idx=0
                self.u.append((opts[idx]-self.offset)/H)
                self.speeds=1+self.u[-1]
                self.info.append([k,*pos[:2],*f,*self.speeds,*((self.pred if self.pred is not None else [0.,0.]))])
            else:self.speeds=1-self.offset/(n-k)
        if self.policy is None and self.rng is None:return
        self.offset+=self.speeds-1
        for sl,t in zip(self.ranges,self.offset):
            v=(k+1+t)/n
            data.ctrl[sl]=opened[sl]+v*v*(3-2*v)*(closed[sl]-opened[sl])
    def arrays(self):
        n=len(self.x)-1
        if n<=0:return None
        return (np.array(self.x[:-1]),np.array(self.u[:n]),np.array(self.x[1:]),np.diff(np.array(self.xy),axis=0)[:,:2])
def run(e,c,j,steps,policy=None,rng=None,title=None,early=None,pose=None):
    a=expand.menu(c[0])[j] if pose is None else np.asarray(pose);e.variant=j//4;e.commands=steps;e.ease=False
    e.trial.motion=e.servo=Servo(e,c,a,policy,None)
    e.servo.early=pre.Early(e.servo,early,rng)
    old=wrist.library;wrist.library=lambda:np.array([a])
    try:r=e.run7(c,0,title,prepared=True)
    finally:wrist.library=old
    return r
def sample(job):
    i,g,k,j=job
    c=scenes(i,g,9)[k];e=setup(i);e.prepare(c)
    rng=np.random.default_rng(g+31*j+k)
    try:r=run(e,c,j,[[0.,0.],[0.,0.]],rng=rng)
    except pre.Finished:r={"reason":"window complete"}
    return e.servo.early.arrays(),r['reason']
if __name__=='__main__':
    rng=np.random.default_rng(91193)
    jobs=[(i,981000+100*g,k,int(j)) for g,i in enumerate(TRAIN+focus*2) for k,j in enumerate(rng.permutation(24)[:9])]
    jobs+= [(i,g+50000,k,int(rng.integers(24))) for i,g,k,j in jobs]
    jobs+= [(i,g+100000,k,int(rng.integers(24))) for i,g,k,j in jobs[:414]]
    rows=[];ids=[]
    with mp.get_context('spawn').Pool(12,initializer=lab.init) as pool,open('samples.jsonl','w') as out:
        for z,(arr,reason) in enumerate(pool.imap(sample,jobs)):
            print(json.dumps([jobs[z],reason,0 if arr is None else len(arr[0])]),file=out,flush=True)
            if arr is not None:rows.append(arr);ids.extend([z]*len(arr[0]))
            if z%24==0:status(f'History samples {z}/{len(jobs)} | {len(ids)} transitions')
    np.savez('data.npz',ids=ids,**{key:np.vstack(a).astype('f') for key,a in zip(['x','u','future','y'],zip(*rows))})
