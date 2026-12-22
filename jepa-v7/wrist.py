import sys,math
sys.path.insert(0,'/home/user/mujoco/OmniHand')
from multi_side import DIR,TOP
from side_grasp import Side,mp,cases
from dual_rgb import *
from contact7 import Trial
from pathlib import Path
H=np.load(DIR/'policy.npy')
def library():
    h=np.r_[H[6],0.,0.,0.,0.]
    a=np.r_[TOP[6],np.zeros(10)]
    a[17:]=[-18,3,0.6,.018]
    b=h.copy();b[17:]=[35,-4,1,.024]
    c=h.copy();c[11]=75;c[17]=-25
    d=c.copy();d[18:]=[4,-1,.03]
    e=h.copy();e[11]=63;e[17:]=[25,-5,1.4,.045]
    small=np.r_[H[0],-15,3,-.5,.022]
    small[13]+=.0025
    midsize=np.r_[H[11],20,-3,.6,.016]
    midsize[13]+=.0015
    vertical=np.r_[TOP[0],np.zeros(10)]
    vertical[0]=np.arctanh(np.tanh(vertical[0])+.0025/.016)
    vertical[17:]=[20,-3,.5,.025]
    narrow=small.copy();narrow[11]=78;narrow[17:]=[24,-2,1,.015]
    return np.array([a,h,b,c,d,e,small,midsize,vertical,narrow])
def hinge(spec):
    for name,axis in [('roll',[0,0,-1]),('pitch',[1,0,0])]:
        spec.body('R_palm').add_joint(name='wrist_'+name,type=mj.mjtJoint.mjJNT_HINGE,axis=axis,armature=.006,damping=.12,limited=True,range=[-1.5,1.5])
    spec.geom('wide_cylinder_geom').priority=1
class Wrist(Side):
    def __init__(self,d):
        self.d=d
        items=list(ITEMS[1:]);items[5]=('wide_cylinder',KIND.mjGEOM_CYLINDER,[d/2000,.023,0],.023,0)
        m=build(items,camera=True,configure=hinge)
        m.cam_pos[m.camera("goal_camera").id]=[0,0,.52]
        self.trial=Trial(m,NAMES)
        self.camera=RGBGoal(m);self.window=None
        self.xyz=[m.joint('wrist_'+a+'_preview').id for a in 'xyz']
        self.adr,self.pitch=[m.joint('wrist_'+a).qposadr[0] for a in ['roll','pitch']]
        self.dof,self.pd=[m.joint('wrist_'+a).dofadr[0] for a in ['roll','pitch']]
        self.inertia=m.body('wide_cylinder').inertia.copy()
        self.links=[m.jnt_qposadr[m.actuator_trnid[i,0]] for i in (0,4,5,7,9)]
    def scan(self,*args):
        w=self.window;self.window=None
        super().scan(*args)
        self.window=w
        rgb=self.camera.last_rgb
        r,g,b=rgb.astype(np.int16).transpose(2,0,1)
        y,x=np.nonzero((r-b>60)&(g-b>15)&(r>100))
        self.est=2*math.sqrt(len(x)/math.pi)*439/self.camera.focal
        if w:
            cv2.drawMarker(rgb,(int(x.mean()),int(y.mean())),(255,40,30),cv2.MARKER_CROSS,12,2)
            uv=self.goal*[1,-1]*self.camera.focal/.518
            cv2.drawMarker(rgb,tuple(np.rint(uv+[127.5,95.5]).astype(int)),(80,255,60),cv2.MARKER_CROSS,12,2)
    def prepare(self,case):
        i,spawn,goal,d,mass,mu=case
        assert d==self.d
        tr=self.trial;m=tr.model;body=m.body('wide_cylinder')
        body.mass[0]=mass/1000;body.inertia[:]=self.inertia*(mass/55)
        m.geom('wide_cylinder_geom').friction[0]=mu
        m.body_quat[tr.wrist]=[0,1,0,0];m.jnt_axis[self.xyz]=np.diag([1,-1,-1])
        mj.mj_setConst(m,tr.data)
        self.scan(i,spawn,goal)
        self.conditions=d,mass,mu
    def run7(self,case,j,title=None,prepared=False):
        if not prepared:self.prepare(case)
        p=library()[j].copy()
        i,spawn,goal,d,mass,mu=case
        self.p=p;tr=self.trial;base=tr.setup
        def setup(*a,**kw):
            base(*a,**kw);tr.data.qpos[self.adr]=math.radians(p[17])
            mj.mj_forward(tr.model,tr.data)
        tr.setup=setup
        samples=[];trace=[];measured=None
        rad=math.pi/180
        initial,dr,dp,grip=p[17:]
        inc=0.
        def feedback(label,step,n,last,delta,data):
            nonlocal inc,measured
            u=step/n;f=u*u*(3-2*u)
            phase={'Close':.55*f,'Lift':.55+.45*f,'Carry':1.,'Lower':1-f}.get(label,0.)
            q=data.qpos[self.adr];pitch=data.qpos[self.pitch]
            q0=initial*(1-f) if label=='Approach' else 0.
            data.qfrc_applied[self.dof]=max(-1.2,min(1.2,65*((q0+dr*phase)*rad-q)-1.35*data.qvel[self.dof]))
            data.qfrc_applied[self.pd]=max(-1.2,min(1.2,65*(dp*phase*rad-pitch)-1.35*data.qvel[self.pd]))
            if last and last.points and measured is None:
                for con in data.contact:
                    if (con.geom1==tr.object and con.geom2 in tr.hand) or (con.geom2==tr.object and con.geom1 in tr.hand):
                        measured=float(con.friction[0]);break
            if grip:
                active=label in ('Close','Lift','Carry','Lower','Touchdown')
                if active and last and last.points:
                    inc=min(grip,inc+.00019) if not last.opposed or last.upward<.35 else max(grip*.3,inc-.00008)
                if active or label=='Release':
                    g=inc*(1-f if label=='Release' else 1)
                    data.ctrl[0]+=phase*dr*.003
                    data.ctrl[4]+=g;data.ctrl[5]+=g;data.ctrl[7]+=g*.85;data.ctrl[9]+=g*.7
            if step in (0,n//2):
                samples.append([label,step,float(q/rad),float(pitch/rad),*data.qpos[self.links].tolist()])
                if not step and label in ('Carry','Release'):
                    z=data.body(NAMES[i]);trace.append([*z.xpos,*z.xquat,last.upward,len(last.points)])
        tr.feedback=feedback
        try:r=self.execute(case[:3],p[:17],i,title)
        finally:tr.setup=base
        if measured is not None:assert abs(measured-mu)<1e-6,(measured,mu)
        r.update(params=p.tolist(),joints=samples,trace=trace,rgb=[*self.pickup,*self.goal],diameter=d,est=self.est,mass=mass,mu=mu,actual_mu=measured,plan=j)
        return r
