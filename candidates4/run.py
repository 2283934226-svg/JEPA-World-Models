from pathlib import Path
root=Path(__file__).resolve().parent
src0=(root.parent/'counter3/sim.py').read_text().split('old=g.Physics.observe')[0]
exec(src0)
# action: delay ms, added roll degrees, ramp ms, pinky target change rad, new pose, local XYZ shift mm
actions={
 'wait160':(160,0,160,0,None,None),
 'rollMinus':(0,-5,200,0,None,None),
 'rollSlow':(0,9,420,0,None,None),
 'waitRoll':(80,5,160,0,None,None),
 'ease':(0,0,180,-.06,None,None),
 'support':(80,0,180,.055,None,None),
 'swap':(0,0,160,0,'swap',None),
 'swapRoll':(0,5,160,0,'swap',None),
 'side':(0,0,160,0,3,[0,0,3]),
 'inward':(0,0,160,0,3,[0,0,-3]),
 'cross':(0,0,160,0,15,None),
 'rotate':(0,0,160,0,3,[3,-3,0])}
class Test(Branch):
 def __init__(self,e,config):
    delay,self.deg,self.ramp,self.bias,*_=config
    super().__init__(e,0);self.rule=delay//80
 def scale(self,label,k):
    if label not in ('Lift','Carry','Lower'):return 0.
    u=min(1.,(k+1)/self.ramp) if label=='Lift' else 1. if label=='Carry' else max(0.,1-(k+1)/self.ramp)
    return u*u*(3-2*u)
 def offset(self,label,k):return self.deg*self.scale(label,k)
 def apply(self,label,k,d):
    if self.bias and label in ('Lift','Carry','Lower'):
        d.ctrl[9]=min(1.48,max(0,d.ctrl[9]+self.bias*self.scale(label,k)))
g.lab.init()
try:
 for n in range(int(sys.argv[1]),144,12):
    doc=json.loads((root.parent/'counter3/raw'/f'{n:03}.json').read_text())
    c=doc['scene'];i=c[0];c[1:3]=map(np.array,c[1:3]);c=tuple(c)
    rollout.scenes=lambda *_:[c]
    e=g.lab.setup(i)
    v=e.trial.gate=Branch(e,0)
    r,_=g.episode((i,0,doc["pose"]),None)
    base=doc["rows"][0]
    assert v.digest==base["state"] and all(r[k]==base[k] for k in ("ok","slip","peak","error","reason")),n
    print("verified",n)
    if any(z["ok"] for z in doc["rows"]):continue
    for name,config in actions.items():
        dest=root/'results'/f'{n:03}_{name}.json'
        if dest.exists():continue
        j=doc['pose'];new,shift=config[-2:]
        if new is not None:j=22-j if new=='swap' else new
        orig=rollout.A[j].copy()
        if shift:rollout.A[j,13:16]+=np.array(shift)*.001
        v=e.trial.gate=Test(e,config)
        r,x=g.episode((i,0,j),None)
        rollout.A[j]=orig
        same=v.digest==doc['rows'][0]['state']
        if new is None:assert same and v.steps[0]==doc['rows'][0]['x']
        dest.write_text(json.dumps(dict(id=n,obj=doc['obj'],name=name,pose=j,config=config,same=same,state=v.digest,hit=r['hit'],**{k:r[k] for k in ('ok','reason','slip','peak','error','time','peakN','risk','phase')}),default=float))
        print(n,name,r['ok'])
finally:g.lab.env.camera.close()
