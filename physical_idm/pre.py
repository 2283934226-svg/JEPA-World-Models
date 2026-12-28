import numpy as np,mujoco as mj,time
UNIT=np.array([.002,.002,.002,.05,.045])
OPTIONS=np.vstack([np.zeros(5),np.eye(5),-np.eye(5),[0,0,1,-1,-1],[0,0,0,1,1],[0,0,0,1,-1],[0,0,0,-1,1]])
class Finished(Exception):pass
class Early:
    def __init__(self,sv,policy,rng):
        self.sv=sv;self.policy=policy;self.rng=rng
        self.cur=np.zeros(5);self.before=[];self.info=[];self.times=[];self.states=[];self.actions=[];self.pos=[]
        self.pred=None;self.prev=None;self.start=None;self.close0=None
    def sense(self,k,d,joint):
        e=self.sv.e;tr=e.trial;m=tr.model
        pos=1000*(joint[:3]-self.start)
        vel=pos-self.prev if self.prev is not None else np.zeros(3)
        self.prev=pos.copy()
        gaps=[.1]*5
        for g,link in tr.hand.items():
            if link=='palm' or not m.geom_contype[g]:continue
            i=['thumb','index','middle','ring','pinky'].index(link)
            gaps[i]=min(gaps[i],mj.mj_geomDistance(m,d,g,tr.object,.1,None))
        rel=d.xpos[tr.wrist]-joint[:3]
        return np.r_[pos/10,vel/10,np.array(gaps)*20,k/400,self.cur,d.qpos[e.links],d.qpos[e.adr],d.qpos[e.pitch],rel*10,self.sv.static],pos
    def step(self,label,step,n,ref,d,joint):
        if label=='Approach' and not step:self.start=joint[:3].copy()
        if label not in ('Approach','Close','Lift'):return
        k=step-n if label=='Approach' else step if label=='Close' else 620+step
        if k< -400:return
        if k<=960 and k%80==0:
            x,pos=self.sense(k,d,joint)
            self.pos.append(pos);self.states.append(x)
            if k==0:self.close0=float(np.linalg.norm(pos[:2]))
            if k==960 and self.rng is not None and self.sv.e.window is None:raise Finished
            if k<400:
                self.before.append(self.sv.first==[None,None])
                self.base=self.cur.copy()
                choices=np.clip(self.cur+OPTIONS,-2,2)
                if self.rng is not None:idx=int(self.rng.integers(1,len(choices))) if self.rng.random()<.30 else 0
                elif self.policy is None:idx=0
                else:
                    t=time.perf_counter_ns()
                    idx,self.pred=self.policy(self.states,choices-self.cur)
                    self.times.append((time.perf_counter_ns()-t)/1e6)
                self.target=choices[idx];self.actions.append(self.target-self.cur)
                self.info.append([k,*pos[:2],int(self.before[-1]),*self.target,*([0.,0.] if self.pred is None else self.pred)])
        if self.policy is None and self.rng is None:return
        if k<400:
            v=(k%80+1)/80
            self.cur=self.base+(self.target-self.base)*(v*v*(3-2*v))
        wrist=1 if k<620 else 1-(step+1)/n
        ref[:]+=self.cur[:3]*UNIT[:3]*wrist
        if k<620:
            fade=min(1.,(619-k)/220)
            d.ctrl[2]+=self.cur[3]*UNIT[3]*fade
            d.ctrl[[4,5,7,9]]+=self.cur[4]*UNIT[4]*fade*np.array([1.,1.,.85,.75])
            d.ctrl[:]=np.clip(d.ctrl,*self.sv.e.trial.model.actuator_ctrlrange.T)
    def arrays(self):
        n=len(self.states)-1
        if n<=0:return None
        return np.array(self.states[:-1]),np.vstack([self.actions,np.zeros((n-len(self.actions),5))])[:n] if n>=len(self.actions) else np.array(self.actions[:n]),np.array(self.states[1:]),np.diff(self.pos,axis=0)[:,:2]
