from pathlib import Path
root=Path(__file__).resolve().parent
exec((root/'run.py').read_text().split('g.lab.init()')[0])
import csv
ids=[int(r['id']) for r in csv.DictReader(open(root/'coverage.csv')) if r['union']=='0']
g.lab.init()
try:
 for n in ids[int(sys.argv[1])::12]:
    doc=json.loads((root.parent/'counter3/raw'/f'{n:03}.json').read_text())
    c=doc['scene'];i=c[0];c[1:3]=map(np.array,c[1:3]);c=tuple(c)
    rollout.scenes=lambda *_:[c]
    e=g.lab.setup(i)
    for z,(j,dy,dz,roll,bias) in enumerate([(3,0,-5,5,0),(3,3,-3,0,0),(3,-3,-3,0,0),(3,0,-3,8,-.04),(15,0,-3,5,0),(19,0,-4,5,0),(7,0,0,0,0),(23,0,0,0,0),(3,5,0,5,.04),(3,-5,0,5,.04)]):
        dest=root/'capsule'/f'{n:03}_{z}.json'
        if dest.exists():continue
        config=(0,roll,320,bias,j,[0,dy,dz])
        orig=rollout.A[j].copy()
        rollout.A[j,13:16]+=np.array(config[-1])*.001
        v=e.trial.gate=Test(e,config)
        r,x=g.episode((i,0,j),None)
        rollout.A[j]=orig
        dest.write_text(json.dumps(dict(id=n,obj=doc['obj'],name=z,pose=j,config=config,state=v.digest,**{k:r[k] for k in ('ok','reason','slip','peak','error','time','peakN','risk','phase','peak_phase','hit')}),default=float))
        print(n,z,r['ok'])
finally:g.lab.env.camera.close()
