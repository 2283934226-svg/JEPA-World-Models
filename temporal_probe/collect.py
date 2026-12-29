import os,sys,json
from pathlib import Path
import numpy as np
assert os.environ.get('GROUP')=='train' and os.environ.get('CATALOG')=='new'
sys.path.insert(0,os.getcwd())
import gate as g, rollout
from physics import Physics
out=Path(__file__).resolve().parent
assert g.no.ALL_NAMES[33:]==('oval42x56x36','oval60x46x38','oval44x64x42','oval54x52x34','cap36x68','cap40x64','cap42x76','cap46x62')
class Capture(g.Gate):
 def __init__(self,e):
    super().__init__(e,0);self.rot=[];self.rel=[]
 def observe(self,label,last,d):
    super().observe(label,last,d)
    tr=self.e.trial
    if label=='Close':
        self.omega=float(np.linalg.norm(d.joint(g.no.ALL_NAMES[self.e.obj]+'_free').qvel[3:]))
        self.rel=[self.buf_pos(tr,d)]
    if label=='Lift':
        self.rot.append(float(np.linalg.norm(d.joint(g.no.ALL_NAMES[self.e.obj]+'_free').qvel[3:])))
        self.rel.append(self.buf_pos(tr,d))
 def buf_pos(self,tr,d):
    return 1000*d.xmat[tr.wrist].reshape(3,3).T@(d.xpos[tr.model.geom_bodyid[tr.object]]-d.xpos[tr.wrist])
import mujoco as mj,contact7
old=Physics.observe
def observe(self,label,last,ev,air):
 old(self,label,last,ev,air)
 if label not in ('Lift','Carry'):return
 tr=self.e.trial;v=tr.gate;d=tr.data;m=tr.model
 if not hasattr(v,'windows'):
    v.windows=[];v.tmp=[];v.air=[];v.ts=[];v.lastpos=v.rel[-1]
 if not hasattr(v,'shadow'):v.shadow=g.Gate(self.e,0)
 g.Gate.observe(v.shadow,'Lift',last,d)
 v.air.append(int(air))
 if len(v.air)%5==0:
    total=weighted=0.
    for j,c in enumerate(d.contact):
        a,b=map(int,c.geom)
        if tr.object not in (a,b) or (b if a==tr.object else a) not in tr.hand or c.efc_address<0:continue
        w=np.zeros(6);mj.mj_contactForce(m,d,j,w)
        if w[0]<contact7.MIN_NORMAL_FORCE:continue
        def vel(geom):
            body=m.geom_bodyid[geom];u=np.empty(6)
            mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,body,u,0)
            return u[3:]+np.cross(u[:3],c.pos-d.xipos[body])
        speed=1000*np.linalg.norm(c.frame.reshape(3,3)[1:]@(vel(a)-vel(b)))
        weighted+=speed*w[0];total+=w[0]
    v.ts.append(weighted/total if total else None)
 if len(v.air)==80:
    pos=v.buf_pos(tr,d);valid=[x for x in v.ts if x is not None]
    v.windows.append(dict(gate=v.shadow.future,air=sum(v.air),touch=len(valid),tangent=float(np.mean(valid)) if len(valid)>=13 else None,drift=float(np.linalg.norm(pos-v.lastpos))))
    v.air=[];v.ts=[];v.lastpos=pos
Physics.observe=observe
def job(job):
 i,j,rep=job
 e=g.lab.setup(i)
 rng=np.random.default_rng(806341+100*i+rep)
 spawn=rng.uniform(-.0055,.0055,2);goal=rng.uniform([-.016,.095],[.056,.145])
 scenes=[(i,spawn,goal,62,w,mu) for w in (55,95,125) for mu in (.5,.85,1.1)]
 rollout.scenes=lambda *_:scenes
 for k,c in enumerate(scenes):
    v=e.trial.gate=Capture(e)
    r,x=g.episode((i,k,j),None)
    assert np.allclose(e.trial.model.body(g.no.ALL_NAMES[i]).mass[0],c[4]/1000) and np.isclose(e.trial.model.geom_friction[e.trial.object,0],c[5])
    yield dict(id=f'{i}_{j}_{rep}_{k}',obj=g.no.ALL_NAMES[i],pose=j,rep=rep,mass=c[4],mu=c[5],gate=v.steps[0],states=x,windows=getattr(v,'windows',[]),stable=int(v.stable),reason=r['reason'],peak=r['peak'],ok=r['ok'])
if __name__=='__main__':
 g.lab.init()
 try:
    i=33+int(sys.argv[1])
    with (out/f'obj{i}.jsonl').open('x') as f:
        for j in [3,19]:
            for rep in range(4):
                for row in job((i,j,rep)):print(json.dumps(row,default=lambda a:a.tolist()),file=f,flush=True)
 finally:g.lab.env.camera.close()
