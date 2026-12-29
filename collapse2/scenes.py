import os,sys,json
from pathlib import Path
import numpy as np
assert os.environ.get('GROUP')=='train' and os.environ.get('CATALOG')=='new'
sys.path.insert(0,os.getcwd())
import gate as g,rollout
root=Path(__file__).resolve().parent
assert g.no.ALL_NAMES[33:]==('oval42x56x36','oval60x46x38','oval44x64x42','oval54x52x34','cap36x68','cap40x64','cap42x76','cap46x62')
g.lab.init()
try:
 for n in range(int(sys.argv[1]),144,12):
    i=33+n//18;j=[3,19][(n//9)%2];k=n%9
    dest=root/f'case{n:03}.json'
    if dest.exists():continue
    rng=np.random.default_rng(293205+n)
    c=(i,rng.uniform(-.0055,.0055,2),rng.uniform([-.016,.095],[.056,.145]),62,[55,95,125][k%3],[.5,.85,1.1][k//3])
    rollout.scenes=lambda *_:[c]
    e=g.lab.setup(i);rows=[]
    for a in range(5):
        v=e.trial.gate=g.Gate(e,a)
        r,x=g.episode((i,0,j),None)
        rows.append(dict(action=a,steps=v.steps,stable=int(v.stable),air_ms=r['air_ms'],**{z:r[z] for z in ('ok','reason','slip','peak','error','time','peakN','risk','phase')}))
    assert all(r['steps'][0]==rows[0]['steps'][0] for r in rows)
    assert all(r['steps'][:2]==rows[1]['steps'][:2] for r in rows[2:])
    dest.write_text(json.dumps(dict(id=n,obj=g.no.ALL_NAMES[i],pose=j,scene=c,rows=rows),default=lambda x:x.tolist()))
    print(n)
finally:g.lab.env.camera.close()
