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
pin=np.array(json.load(open(DIR/'vision_angle/complex/pinch.json'))[1][1])
class Wrist(Side):
    def __init__(self,d):
        self.d=d
        items=list(ITEMS[1:]);items[5]=('wide_cylinder',KIND.mjGEOM_CYLINDER,[d/2000,.023,0],.023,0)
        if d<=2:
            items[5]=('wide_cylinder',KIND.mjGEOM_BOX,[.105,.004,.004],.004,0)
            if d==2:items[6]=('short_block',KIND.mjGEOM_BOX,[.105,.004,.004],.004,0)
        m=build(items,camera=True,configure=hinge)
        m.cam_pos[m.camera("goal_camera").id]=[0,0,.52]
        self.trial=Trial(m,NAMES)
        self.trial.pair=d==2
        if d<=2:
            self.trial.drop_bias=0.008   # V11: lower the drop so both sticks reliably land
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
        if d==2:
            second=m.body('short_block')
            second.mass[0]=mass/1000;second.inertia[:]=body.inertia
            m.geom('short_block_geom').priority[0]=1;m.geom('short_block_geom').friction[0]=mu
            mj.mj_setConst(m,tr.data)
        self.scan(i,spawn,goal)
        if d<=2:self.pickup*=.477/.439
        self.conditions=d,mass,mu
    def run7(self,case,j,title=None,prepared=False):
        if not prepared:self.prepare(case)
        p=library()[j].copy()
        self.trial.variant=getattr(self,"variant",0)
        gain,turn,limit=getattr(self,'gains',(1.,1.,12.))
        if self.d<=2:
            custom=pin.copy()
            custom[13:16]+=[.0025,0,-.002]
            custom[13:16]+=getattr(self,'shift',np.zeros(3))
            v=self.v
            custom[10:13]+=[v[3],v[4],v[5]]
            a=math.radians(custom[10])
            custom[13:16]+=np.array([math.cos(a)*v[0]+math.sin(a)*v[1],-math.sin(a)*v[0]+math.cos(a)*v[1],v[2]])*.001
            custom[17:21]+=v[6:10]
            # v[17] is the grip increment (squeeze strength); previously a fixed .008.
            grip = float(v[17]) if len(v) > 17 else .008
            p=np.r_[custom[:17],v[14],v[15],v[16],grip]
        self.meter=[0.]*5
        self.record=[]
        i,spawn,goal,d,mass,mu=case
        self.p=p;tr=self.trial;base=tr.setup
        def setup(*a,**kw):
            base(*a,**kw);tr.data.qpos[self.adr]=math.radians(p[17])
            mj.mj_forward(tr.model,tr.data)
        tr.setup=setup
        self.v=np.array(self.v)
        samples=[];trace=[];measured=None
        rad=math.pi/180
        initial,dr,dp,grip=p[17:]
        grip_floor=getattr(self,'grip_floor',0.3)
        inc=0.
        anchor=None
        correction=0.;wr=0.;wp=0.;force=0.;slip=0.
        def feedback(label,step,n,last,delta,data):
            nonlocal inc,measured,anchor,correction,wr,wp,force,slip
            u=step/n;f=u*u*(3-2*u)
            phase={'Wait':.55,'Close':.55*f,'Lift':.55+.45*f,'Carry':1.,'Lower':1-f}.get(label,0.)
            q=data.qpos[self.adr];pitch=data.qpos[self.pitch]
            q0=initial*(1-f) if label=='Approach' else 0.
            data.qfrc_applied[self.dof]=max(-1.2,min(1.2,65*((q0+dr*phase)*rad-q)-1.35*data.qvel[self.dof]))
            data.qfrc_applied[self.pd]=max(-1.2,min(1.2,65*(dp*phase*rad-pitch)-1.35*data.qvel[self.pd]))
            if last and last.points and measured is None:
                for con in data.contact:
                    if (con.geom1==tr.object and con.geom2 in tr.hand) or (con.geom2==tr.object and con.geom1 in tr.hand):
                        measured=float(con.friction[0]);break
            freeze=label in ('Lift','Carry') and getattr(self,'guard',None) is not None and self.guard.mode!='manual' and self.physics.active<4
            if grip:
                active=label in ('Wait','Close','Lift','Carry','Lower','Touchdown')
                if not freeze and active and last and last.points:
                    inc=min(grip,inc+.00019) if not last.opposed or last.upward<.35 else max(grip*grip_floor,inc-.00008)
                if active or label=='Release':
                    g=inc*(1-f if label=='Release' else 1)
                    data.ctrl[0]+=phase*dr*.003
                    data.ctrl[4]+=g;data.ctrl[5]+=g;data.ctrl[7]+=g*.85;data.ctrl[9]+=g*.7
            if step%5==0:
                pts=last.points if last else []
                total=sum(pt[3] for pt in pts)
                thumb=sum(pt[3] for pt in pts if pt[2]=='thumb')
                force=.7*force+.3*total
                rel=data.xmat[tr.wrist].reshape(3,3).T@(data.xpos[tr.model.geom_bodyid[tr.object]]-data.xpos[tr.wrist])
                if label=='Lift' and anchor is None:anchor=rel.copy()
                disp=(rel-anchor)*1000 if anchor is not None else np.zeros(3)
                slip=float(np.linalg.norm(disp))
                active=label in ('Wait','Close','Lift','Carry','Lower','Touchdown')
                if freeze:pass
                elif active and pts:
                    pressure=max(0.,force-limit)
                    need=min(1.,slip/3)+max(0.,1-force/3)
                    target=gain*max(-.05,min(.055,.025*need-.004*pressure))
                    correction+=.08*(target-correction)
                    balance=(2*thumb-total)/max(total,.3)
                    wr+=.06*(turn*max(-1.8,min(1.8,-.3*disp[1]-.45*balance))-wr)
                    wp+=.06*(turn*max(-1.,min(1.,.18*disp[2]+.24*balance))-wp)
                else:
                    correction*=.9;wr*=.9;wp*=.9
                self.meter=[slip,force,correction,wr,wp]
                if step%25==0:self.record.append([label,step,*[round(float(a),5) for a in self.meter]])
            if gain or turn:
                data.qfrc_applied[self.dof]=max(-1.2,min(1.2,data.qfrc_applied[self.dof]+65*rad*wr))
                data.qfrc_applied[self.pd]=max(-1.2,min(1.2,data.qfrc_applied[self.pd]+65*rad*wp))
                for idx,scale in ((0,.24),(2,.35),(4,1.),(5,1.),(7,.82),(9,.68)):
                    data.ctrl[idx]=min(tr.model.actuator_ctrlrange[idx,1],max(tr.model.actuator_ctrlrange[idx,0],data.ctrl[idx]+scale*correction))
            scale=f if label=='Close' else 1-f if label=='Release' else 0 if label in ('Approach','Settle') else 1
            for idx,adj in zip((4,5,7,9),self.v[10:14]):
                data.ctrl[idx]=max(0.,min(1.48,data.ctrl[idx]+scale*adj))
            if label=='Close' and step==int(.7*n) and hasattr(self,'pre'):
                self.pre()
            if getattr(self,'ease',False) and label in ('Close','Lift'):
                # early pressure relief ramps out before Carry
                fraction=max(0.,(step/n-.7)/.3) if label=='Close' else 1-step/n
                for idx in (4,5,7,9):
                    data.ctrl[idx]=max(0.,data.ctrl[idx]-.025*fraction)
            if label in ('Carry','Lower') and step==0 and hasattr(self,'replan'):
                self.replan(1 if label=='Carry' else 2)
            if hasattr(self,'commands') and label in ('Carry','Lower','Touchdown'):
                act=self.commands[0 if label=='Carry' else 1]
                for j,a in zip((self.dof,self.pd),act):
                    data.qfrc_applied[j]=np.clip(data.qfrc_applied[j]+.7*a*min(step/100,1),-1.2,1.2)
            if hasattr(self,"guard"):self.guard.update(label,step,last,data)
            if hasattr(self,"physics") and self.physics.active:self.physics.project(label,step,last,data,delta)
            if hasattr(tr,"gate"):tr.gate.apply(label,step,data)
            if step in (0,n//2):
                samples.append([label,step,float(q/rad),float(pitch/rad),*data.qpos[self.links].tolist()])
                if not step and label in ('Carry','Release'):
                    z=data.body(NAMES[i]);trace.append([*z.xpos,*z.xquat,last.upward,len(last.points)])
        tr.feedback=feedback
        try:r=self.execute(case[:3],custom if d<=2 else p[:17],i,title)
        finally:tr.setup=base
        if measured is not None and abs(measured-mu) > 1e-6:
            raise ValueError((measured,mu))
        r.update(params=p.tolist(),joints=samples,trace=trace,rgb=[*self.pickup,*self.goal],diameter=d,est=self.est,mass=mass,mu=mu,actual_mu=measured,plan=j)
        r.update(tr.dual)
        r.update(gains=[gain,turn,limit],feedback=self.record)
        return r
