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
(out/"camera").mkdir(exist_ok=True)
for case in cfg['cases']:
 n=case['id']
 files=[out/k/f'{n:03}.json' for k in ['MLP','JEPA']]
 if not all(f.exists() for f in files):continue
 hashes=[json.loads(p.read_text())['rgb_sha'] for p in files]
 if hashes[0]==hashes[1]:continue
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
 target=out/"camera"/f"{n:03}.json"
 if target.exists():continue
 found={}
 for z in range(300):
    e.prepare(scene)
    h=sha(e.camera.last_rgb.tobytes())
    if h not in found:found[h]=(e.pickup.copy(),e.goal.copy(),e.camera.last_rgb.copy())
    if all(v in found for v in hashes):break
 print(n,hashes,[(k,a.tolist(),b.tolist()) for k,(a,b,_) in found.items()])
 if all(v in found for v in hashes):
    a,b=[found[v] for v in hashes]
    target.write_text(json.dumps(dict(hashes=hashes,pixels=int(np.any(a[2]!=b[2],axis=2).sum()),pickup=[x[0].tolist() for x in (a,b)],goal=[x[1].tolist() for x in (a,b)]),indent=2))
    print('different pixels' ,np.any(a[2]!=b[2],axis=2).sum(),'pickup/goal equal',np.array_equal(a[0],b[0]),np.array_equal(a[1],b[1]))
 e.camera.close()
