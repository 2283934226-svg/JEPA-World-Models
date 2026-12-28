import numpy as np
LIMIT=12.
class Physics:
 def __init__(self,e,active):
    self.e=e;self.active=active;self.f=0.;self.peak=0.;self.excess=0.;self.over=0;self.n=0;self.air=0;self.slip=0.;self.peak10=0.;self.impact='';self.airslip=0;self.series=[];self.mode="READY" if active else "OFF";self.changed=0
    self.profile={};self.peak_phase='';self.peak_k=0;self.braked=0
    self.bias=np.zeros(4);self.counts={}
    self.joints=[(a,int(e.trial.model.jnt_qposadr[j]),int(e.trial.model.jnt_dofadr[j])) for a in [0,2,4,5,7,9] for j in [e.trial.model.actuator_trnid[a,0]]]
 def observe(self,label,last,ev,air):
    if label not in ('Lift','Carry','Lower','Touchdown','Release'):return
    force=sum(p[3] for p in last.points)
    row=self.profile.setdefault(label,[0,0.,0,0.])
    if force>self.peak:self.peak_phase=label;self.peak_k=row[0]
    row[0]+=1;row[1]=max(row[1],force);row[2]+=int(force>LIMIT);row[3]+=max(0,force-LIMIT)*.001
    self.n+=1;self.f+=.09516*(force-self.f)
    self.peak=max(self.peak,force);self.peak10=max(self.peak10,self.f)
    self.excess+=.001*max(0.,force-LIMIT);self.over+=int(force>LIMIT)
    self.air+=int(air);self.slip=ev.slip*1000
    if air and self.slip>6:self.airslip+=1
    if self.n%20==1:self.series.append([label,self.n,round(float(self.f),3),round(self.slip,3),round(last.overlap*1000,4),self.mode])
    if last.overlap>.0005:
        tr=self.e.trial;m=tr.model;own=m.geom_bodyid
        def who(g):return 'object' if own[g]==own[tr.object] else 'hand' if g in tr.hand else m.geom(g).name
        def valid(g,h):return own[g]==own[tr.object] or (g in tr.hand and h in tr.obstacles)
        ct=min((c for c in tr.data.contact if valid(*c.geom) or valid(*c.geom[::-1])),key=lambda c:c.dist)
        self.impact='/'.join(sorted(who(g) for g in ct.geom))
 def metrics(self):
    return dict(profile=self.profile,peak_phase=self.peak_phase,peak_k=self.peak_k,brake_ms=self.braked,peakN=self.peak,filteredN=self.peak10,over_ms=self.over,excess_Ns=self.excess,air_ms=self.air,measured_ms=self.n,hit=self.impact,changed_ms=self.changed,rules=self.counts,series=self.series)
 def project(self,label,k,last,d,delta):
    if not self.active or label not in ('Lift','Carry','Lower','Touchdown','Release'):return
    tr=self.e.trial;g=self.e.guard
    before=(delta[2],d.qfrc_applied[self.e.dof],d.qfrc_applied[self.e.pd])
    change=0.
    if k%5==0:
        force=self.f
        alarms=[]
        # bounded friction reserve from measured load and conservative friction
        minforce=min(6.,max(2.2,abs(last.upward)*2.4))
        if last.points and label in ('Lift','Carry','Lower') and not last.landed:
            weak=max(0.,min(1.,(minforce-force)/2))
            sliding=max(0.,min(1.,(self.slip-.6)/2.4))
            if not last.opposed:weak=max(weak,.35)
        else:weak=sliding=0.
        # Approach a soft limit before the hard overlap cutoff.
        crowd=min(1.,max(0.,(last.overlap*1000-.28)/.19)) if last.points and not last.supported else 0.
        pressure=max(crowd,min(1.,max(0.,(force-7)/4)))
        if pressure:alarms.append('RELIEF')
        if weak or sliding:alarms.append('HOLD')
        self.extra=(.009*weak+.012*sliding)*(1-pressure)-.022*pressure
        self.gap=.1
        if label in ('Lower','Touchdown') and last.points:
            import mujoco as mj
            self.gap=mj.mj_geomDistance(tr.model,d,tr.object,tr.tray,.04,None)
        if self.gap<.012:alarms.append('LAND')
        self.alarms=alarms
    # project the smoothed IDM command into a narrower envelope
    u=g.u;phase=label in ('Lift','Carry')
    alarms=self.alarms.copy()
    a=min(.024,max(-.008,u[0]))-u[0] if phase else 0.
    b=min(.028,max(-.006,u[1]))-u[1] if phase else 0.
    w1=min(.085,max(-.085,u[2]))-u[2] if phase else 0.
    w2=min(.075,max(-.075,u[3]))-u[3] if phase else 0.
    if self.active>=4 and phase:
        alarms.append('HYBRID')
    if self.active==3 and phase:
        # Preserve contact under load. Limit wrist tilting more strongly during slip.
        if self.slip>.6 or not last.opposed:
            b=max(b,-u[1])
        w1=min(.05,max(-.05,u[2]))-u[2]
        w2=min(.05,max(-.05,u[3]))-u[3]
    if a or b or w1 or w2:alarms.append('LIMIT')
    if self.active==3 and self.gap<.012 and not last.landed:
        self.extra=max(self.extra,0.)
    self.bias[0]+=.055*(a+.5*self.extra-self.bias[0])
    self.bias[1]+=.055*(b+self.extra-self.bias[1])
    for idx,w in ((0,.7),(2,1.),(4,1.),(5,1.),(7,.82),(9,.68)):
        lo,hi=tr.model.actuator_ctrlrange[idx]
        prev=d.ctrl[idx]
        d.ctrl[idx]=min(hi,max(lo,prev+w*self.bias[int(idx>=4)]))
        change=max(change,abs(d.ctrl[idx]-prev))
    if self.active==3 and label in ('Lift','Carry','Lower','Touchdown'):
        # Slow the fast final approach only before opposed contact.
        if label=='Lift' and k<55 and not last.opposed:
            for a,q,j in self.joints:
                speed=d.qvel[j]
                if speed>.65 and d.ctrl[a]>d.qpos[q]:
                    amount=min(.012,.009*(speed-.65),d.ctrl[a]-d.qpos[q])
                    d.ctrl[a]-=amount
                    change=max(change,amount)
            if change>1e-5:alarms.append('SOFT')
        # Unload a slipping grasp by limiting horizontal acceleration.
        if label=='Carry' and self.slip>1.0 and last.points:
            for axis in (0,1):
                v=d.qvel[tr.dofs[axis]]
                drive=1100*delta[axis]-18*v
                limited=max(-1.6,min(1.6,drive))
                if limited!=drive:
                    delta[axis]=(limited+18*v)/1100
                    alarms.append('SLOW');change=1.
    in_window=(self.active==5 and label=='Lift' and k<240) or (self.active==6 and label=='Lower' and 510<=k<750)
    if in_window:
        brake=0.
        for a,q,j in self.joints:
            speed=d.qvel[j]
            if speed>.25 and d.ctrl[a]>d.qpos[q]:
                amount=min(.020,.012*(speed-.25),d.ctrl[a]-d.qpos[q],d.ctrl[a]-tr.model.actuator_ctrlrange[a,0])
                d.ctrl[a]-=max(0.,amount)
                brake=max(brake,amount)
        if brake>1e-5:
            self.braked+=1;alarms.append('BRAKE')
            change=max(change,brake)
    if self.active==2 and label!='Release':
        brake=0.
        for a,q,j in self.joints:
            cmd=d.ctrl[a];velocity=d.qvel[j]
            if velocity>.25 and cmd>d.qpos[q]:
                cap=d.qpos[q]+max(.004,.039-.024*velocity)
                target=max(tr.model.actuator_ctrlrange[a,0],min(cap,cmd-.009*(velocity-.25)))
                brake=max(brake,cmd-target)
                d.ctrl[a]=target
        if brake>1e-5:alarms.append('BRAKE')
        change=max(change,brake)
    for idx,v in ((self.e.dof,w1),(self.e.pd,w2)):
        d.qfrc_applied[idx]=min(1.2,max(-1.2,d.qfrc_applied[idx]+v))
    if self.gap<.012:
        # Limit downward drive near the receiving surface, without moving the object directly.
        v=d.qvel[tr.dofs[2]]
        if v<-.025:delta[2]+=min(.003,25*(-.025-v)/1100.)
        if last.landed:delta[2]=max(delta[2],-.001)
    self.mode='+'.join(alarms) or 'MONITOR'
    if change>1e-5 or abs(before[0]-delta[2])>1e-6 or abs(before[1]-d.qfrc_applied[self.e.dof])+abs(before[2]-d.qfrc_applied[self.e.pd])>1e-5:self.changed+=1
    for a in alarms:self.counts[a]=self.counts.get(a,0)+1
