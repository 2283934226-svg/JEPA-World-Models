p='wrist.py'
s=open(p).read().replace('class Wrist','''pin=np.array(json.load(open(DIR/'vision_angle/complex/pinch.json'))[1][1])
class Wrist''').replace('        m=build(items','''        if d<=2:
            items[5]=('wide_cylinder',KIND.mjGEOM_BOX,[.105,.004,.004],.004,0)
            if d==2:items[6]=('short_block',KIND.mjGEOM_BOX,[.105,.004,.004],.004,0)
        m=build(items''').replace('        self.camera=RGBGoal','''        self.trial.pair=d==2
        self.camera=RGBGoal''').replace("        self.scan(i,spawn,goal)","""        if d==2:
            second=m.body('short_block')
            second.mass[0]=mass/1000;second.inertia[:]=body.inertia
            m.geom('short_block_geom').priority[0]=1;m.geom('short_block_geom').friction[0]=mu
            mj.mj_setConst(m,tr.data)
        self.scan(i,spawn,goal)
        if d<=2:self.pickup*=.477/.439""").replace("        p=library()[j].copy()",'''        p=library()[j].copy()
        gain,turn,limit=getattr(self,'gains',(1.,1.,12.))
        if self.d<=2:
            custom=pin.copy()
            custom[13:16]+=[.0025,0,-.002]
            custom[13:16]+=getattr(self,'shift',np.zeros(3))
            p=np.r_[custom[:17],0.,0.,0.,0.]
        self.meter=[0.]*5
        self.record=[]''').replace('        def feedback','''        anchor=None
        correction=0.;wr=0.;wp=0.;force=0.;slip=0.
        def feedback''').replace('nonlocal inc,measured','nonlocal inc,measured,anchor,correction,wr,wp,force,slip').replace('            if step in (0,n//2):','''            if step%5==0:
                pts=last.points if last else []
                total=sum(pt[3] for pt in pts)
                thumb=sum(pt[3] for pt in pts if pt[2]=='thumb')
                force=.7*force+.3*total
                rel=data.xmat[tr.wrist].reshape(3,3).T@(data.xpos[tr.model.geom_bodyid[tr.object]]-data.xpos[tr.wrist])
                if label=='Lift' and anchor is None:anchor=rel.copy()
                disp=(rel-anchor)*1000 if anchor is not None else np.zeros(3)
                slip=float(np.linalg.norm(disp))
                active=label in ('Close','Lift','Carry','Lower','Touchdown')
                if active and pts:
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
            if step in (0,n//2):''').replace('case[:3],p[:17],i,title','case[:3],custom if d<=2 else p[:17],i,title').replace('        return r\n','''        r.update(gains=[gain,turn,limit],feedback=self.record)
        return r
''')
open(p,'w').write(s)
p='contact7.py'
s=open(p).read().replace('        mj.mj_forward(model, data)','''        if getattr(self,'pair',False):
            a=data.joint('wide_cylinder_free').qpos
            b=data.joint('short_block_free').qpos
            b[:]=a;a[1]-=.005;b[1]+=.005
        mj.mj_forward(model, data)''',1).replace('        target = TRANSFER','''        if self.pair:
            other=model.geom('short_block_geom').id
            ev2=GraspEvidence(float(model.body('short_block').mass[0]*9.81))
            settled2=deque(maxlen=160);carry2=0
        target = TRANSFER''').replace('                position = part_joint','''                if self.pair:
                    s2=contacts(model,data,other,self.hand,self.tray,hand_obstacles=self.obstacles)
                    p2=data.joint('short_block_free').qpos[:3].copy()
                    flying=label in ('Lift','Carry') and p2[2]>SUPPORT_HEIGHT+.050
                    ev2.observe(s2,data.xmat[self.wrist].reshape(3,3).T@(data.xpos[model.geom_bodyid[other]]-data.xpos[self.wrist]),flying)
                    carry2+=label=='Carry' and flying
                    if label=='Settle':settled2.append(p2)
                    last.overlap=max(last.overlap,s2.overlap)
                position = part_joint''').replace('                if draw and','''                if self.pair:last.points.extend(s2.points)
                if draw and''').replace('        reason = "verified"','''        if self.pair:
            holds=holds and ev2.verified(DT) and carry2>=880
            placed=placed and s2.landed and len(settled2)==160 and np.max(np.ptp(settled2,axis=0))<.003 and np.linalg.norm(settled2[-1][:2]-target)<tolerance
            evidence.slip=max(evidence.slip,ev2.slip)
        reason = "verified"''')
open(p,'w').write(s)
