import sys,os,json,hashlib
from pathlib import Path
sys.path.insert(0,os.getcwd())
import gate as g,wrist,decision,mujoco as mj,numpy as np, torch
out=Path(__file__).resolve().parent
kind=sys.argv[1];assert kind in ('MLP','JEPA')
cfg=json.loads((out/'plan.json').read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
for a,v in cfg['hashes'].items():
 if a.endswith('.pt') and kind not in a:continue
 assert sha(Path(a).read_bytes())==v
idx=35;name='irregular9';half=np.array(cfg['dims'])/2000
items=list(g.no.ALL_ITEMS);items[idx]=(name,mj.mjtGeom.mjGEOM_BOX,half.tolist(),half[2],1)
g.no.ALL_ITEMS=tuple(items);g.no.ALL_NAMES=tuple(a[0] for a in items);g.no.ALL_LABELS=g.no.ALL_NAMES;g.no.patch()
orig=wrist.hinge
def configure(s):
 orig(s);s.add_mesh(name='newpoly',uservert=np.ravel(cfg['vertices']).tolist())
 geom=s.geom(name+'_geom');geom.type=mj.mjtGeom.mjGEOM_MESH;geom.meshname='newpoly'
wrist.hinge=configure
suffix=kind+'_'+str(cfg['checkpoint'])
def load(model,prefix):
 model.load_state_dict(torch.load(prefix+suffix+'.pt',weights_only=True));return model.eval()
net=load(g.assess.Goals(),'multi_');idm=load(g.assess.Net(),'');rule=load(decision.Decision(),'gate_').choose
for case in cfg['cases'][int(sys.argv[2])::6]:
 n=case['id'];dest=out/kind/f'{n:03}.json'
 if dest.exists():continue
 np.random.seed(n);torch.manual_seed(n)
 e=g.lab.env=g.lab.MultiWrist(idx);tr=e.trial;m=tr.model
 assert m.geom(name+'_geom').type[0]==mj.mjtGeom.mjGEOM_MESH
 base=tr.setup
 def setup(*a,**kw):
    base(*a,**kw)
    angle=case['yaw']/2
    tr.data.joint(name+'_free').qpos[3:]=[np.cos(angle),0.,0.,np.sin(angle)]
    mj.mj_forward(m,tr.data)
    initial.append(sha(np.r_[tr.data.qpos,tr.data.qvel,tr.data.ctrl].tobytes()))
 tr.setup=setup;initial=[]
 scene=(idx,np.array(case['start']),np.array(case['goal']),62,cfg['mass'],cfg['mu'])
 g.play.__globals__['scenes']=lambda *_:[scene]
 g.assess.nets={'multi_'+suffix:g.assess.Planner(net,idm,True)}
 detail={};run=tr.run
 def record(*a,**kw):
    detail.update(run(*a,**kw));return detail.copy()
 tr.run=record
 try:
    r=g.execute((idx,0,cfg['pose']),'multi_'+suffix,rule)
    assert len(initial)>=2 and len(r['steps'])>=1
    r.update(id=n,start_hash=initial,rgb_sha=sha(e.camera.last_rgb.tobytes()),pose_sha=sha(g.A[cfg['pose']].tobytes()),hit=e.physics.impact,**{k:detail[k] for k in ['airborne_ms','opposed_ms','supporting_hand_ms','external_support_ms']})
    dest.with_suffix('.tmp').write_text(json.dumps(r,default=lambda x:x.tolist()));dest.with_suffix('.tmp').rename(dest)
    print(kind,n,r['reason'])
 finally:
    e.camera.close()
    import gc
    g.lab.env=None
    del base,run,tr,e,m
    gc.collect()
