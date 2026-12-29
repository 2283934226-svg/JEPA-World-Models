import os,sys,json,hashlib,mujoco as mj
from pathlib import Path
import numpy as np
assert os.environ['GROUP']=='train' and os.environ['CATALOG']=='new'
sys.path.insert(0,os.getcwd())
import gate as g,rollout
root=Path(__file__).resolve().parent
assert g.no.ALL_NAMES[33:]==('oval42x56x36','oval60x46x38','oval44x64x42','oval54x52x34','cap36x68','cap40x64','cap42x76','cap46x62')
import wrist,inspect,textwrap
src=textwrap.dedent(inspect.getsource(wrist.Wrist.run7))
assert src.count('q0+dr*phase')==1
exec(src.replace('q0+dr*phase','q0+dr*phase+tr.gate.offset(label,step)'),vars(wrist))
wrist.Wrist.run7=wrist.run7
class Branch(g.Gate):
 def __init__(self,e,a):
    super().__init__(e,int(a==4));self.a=a;self.digest=None;self.frames=[]
 def wait(self):
    if self.digest is None:
        tr=self.e.trial;m=tr.model;spec=mj.mjtState.mjSTATE_INTEGRATION
        buf=np.empty(mj.mj_stateSize(m,spec));mj.mj_getState(m,tr.data,buf,spec)
        self.digest=hashlib.sha256(buf.tobytes()).hexdigest()
    return super().wait()
 def offset(self,label,k):
    if self.a!=3 or label not in ('Lift','Carry','Lower'):return 0.
    u=min(1.,(k+1)/160) if label=='Lift' else 1. if label=='Carry' else max(0.,1-(k+1)/160)
    return 5*u*u*(3-2*u)
 def apply(self,label,k,d):
    if label in ('Close','Wait','Lift','Carry','Lower','Touchdown','Release'):
        rate=min(1.,(k+1)/450) if label=='Close' else max(0.,1-(k+1)/400) if label=='Release' else 1.
        d.ctrl[5]=min(1.48,d.ctrl[5]+.46*rate)
        d.ctrl[7]=min(1.48,d.ctrl[7]+.19*rate)
    if label not in ('Lift','Carry','Lower'):return
    e=self.e;tr=e.trial
    u=min(1.,(k+1)/160) if label=='Lift' else 1. if label=='Carry' else max(0.,1-(k+1)/160)
    w=u*u*(3-2*u)
    if self.a in (1,2,5):
        j,v={1:(0,.04),2:(5,-.04),5:(7,.06)}[self.a]
        lo,hi=tr.model.actuator_ctrlrange[j]
        d.ctrl[j]=min(hi,max(lo,d.ctrl[j]+w*v))
old=g.Physics.observe
def monitor(self,label,last,ev,air):
 old(self,label,last,ev,air)
 if label in ('Lift','Carry') and self.n%10==0:
    e=self.e;tr=e.trial;d=tr.data
    f=[0.]*6
    for p in last.points:f[['thumb','index','middle','ring','pinky','palm'].index(p[2])]+=p[3]
    tr.gate.frames.append([*f,np.rad2deg(d.qpos[e.adr]),last.upward,float(air),ev.slip*1000])
g.Physics.observe=monitor
g.lab.init()
try:
 for n in range(int(sys.argv[1]),24,12):
    i=33+n//3;j=3;k=[0,4,8][n%3]
    dest=root/'extra'/f'{n:03}.json'
    if dest.exists():continue
    rng=np.random.default_rng(484120+n)
    c=(i,rng.uniform(-.0055,.0055,2),rng.uniform([-.016,.095],[.056,.145]),62,[55,95,125][k%3],[.5,.85,1.1][k//3])
    rollout.scenes=lambda *_:[c]
    e=g.lab.setup(i);rows=[]
    for a in range(6):
        v=e.trial.gate=Branch(e,a)
        r,x=g.episode((i,0,j),None)
        if not v.steps:break
        rows.append(dict(a=a,state=v.digest,x=v.steps[0],future=v.future,frames=v.frames,stable=int(v.stable),**{z:r[z] for z in ('ok','reason','slip','peak','error','time','peakN','risk','phase')}))
    if not rows:print(n,'precontact abort');continue
    assert rows[0]['state'] and all(r['state']==rows[0]['state'] and r['x']==rows[0]['x'] for r in rows)
    dest.write_text(json.dumps(dict(id=n,obj=g.no.ALL_NAMES[i],pose=j,scene=c,rows=rows),default=lambda x:x.tolist()))
    print(n)
finally:g.lab.env.camera.close()
