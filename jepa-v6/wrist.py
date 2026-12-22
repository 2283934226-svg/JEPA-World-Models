import sys
sys.path.insert(0,'/home/user/mujoco/OmniHand')
from multi_side import DIR,TOP,SIDE
from side_grasp import Side,mp,cases,WIDE,OUT
from dual_rgb import *
from pathlib import Path
H=np.load(DIR/'policy.npy')
def hinge(spec):
    spec.body('R_palm').add_joint(name='forearm_roll',type=mj.mjtJoint.mjJNT_HINGE,axis=[0,0,-1],armature=.006,damping=.12,limited=True,range=[-1.5,1.5])
class Wrist(Side):
    def __init__(self):
        m=build(ITEMS[1:],camera=True,configure=hinge)
        m.cam_pos[m.camera("goal_camera").id]=[0,0,.52]
        self.trial=Trial(m,NAMES)
        self.camera=RGBGoal(m);self.window=None
        self.xyz=[m.joint('wrist_'+a+'_preview').id for a in 'xyz']
        self.adr=m.joint('forearm_roll').qposadr[0]
        self.dof=m.joint('forearm_roll').dofadr[0]
    def run6(self,case,p,title=None):
        i,spawn,goal=case
        self.align(p);self.scan(i,spawn,goal)
        self.p=p
        tr=self.trial
        base=tr.setup
        def setup(*a,**kw):
            base(*a,**kw)
            tr.data.qpos[self.adr]=np.deg2rad(p[17])
            mj.mj_forward(tr.model,tr.data)
        tr.setup=setup
        samples=[];trace=[]
        def feedback(label,step,n,last,delta,data):
            u=min(1.,step/(n*.78)) if label=='Approach' else 1.
            ref=(1-u*u*(3-2*u))*np.deg2rad(p[17])
            q=data.qpos[self.adr]
            data.qfrc_applied[self.dof]=np.clip(65*(ref-q)-1.35*data.qvel[self.dof],-1.2,1.2)
            if step==0:
                samples.append([label,float(p[12]+np.rad2deg(q))])
                if label in ['Carry','Release']:
                    b=data.body(NAMES[i]);trace.append([*b.xpos,*b.xquat,last.upward,len(last.points)])
        tr.feedback=feedback
        try:r=self.execute(case,p[:17],i,title)
        finally:tr.setup=base
        r.update(params=p.tolist(),roll=samples,trace=trace,rgb=[*self.pickup,*self.goal])
        return r
def init():
    global task
    task=Wrist()
def run(job):return task.run6(*job)
def library(i):
    top=np.r_[TOP[i],np.zeros(7)]
    h=np.r_[H[i],0.]
    a=h.copy();a[17]=-35
    b=h.copy();b[17]=35
    d=h.copy();d[11]=75;d[17]=-25
    e=h.copy();e[10]=180;e[17]=30
    return np.array([top,h,a,b,d,e])
if __name__=='__main__':
    init();print(task.trial.model.joint('forearm_roll').range)
    for p in library(6):
        r=run((cases(760001,[6],1)[0],p))
        print(r['reason'],r['max_overlap_mm'],r['roll'][:3])
