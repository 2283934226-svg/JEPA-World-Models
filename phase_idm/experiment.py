from pathlib import Path
import json,multiprocessing as mp
import numpy as np
import novel_objects as no
no.patch()
from multi import MultiWrist,run_action,D
from wrist import library,cases
from nn_grasp import GraspLibrary
lib=GraspLibrary('../omnihand-vla')
base=library()
def candidates(row):
    a=lib.actions[row][np.argsort(-lib.cov[row],kind='stable')].copy()
    for j,x in enumerate(a):
        if np.abs(x[13:16]).max()>.10:
            # Old perturbations used metres. Recover a nearby nominal pose and perturb in mm.
            origin=min(base,key=lambda b:np.linalg.norm((b[:10]-x[:10])))
            x[13:16]=origin[13:16]+np.clip((x[13:16]-origin[13:16])*.001,-.009,.009)
    assert abs(a[:,13:16]).max()<.1
    return a
env=None
def run(job):
    global env
    i,k,c,j,a=job
    if env is None or env.obj!=i:
        if env:env.camera.close()
        env=MultiWrist(i);env.gains=[1.,1.,12.];env.v=np.zeros(18);env.shift=np.zeros(3)
    r=run_action(env,c,a)
    for key in ('feedback','joints','offsets'):r.pop(key,None)
    r.update(obj=i,index=k,j=j)
    assert r['actual_mu'] is None or abs(r['actual_mu']-c[-1])<1e-6
    return r
def scenes(i,seed,n):
    return [(*c,D,[55,95,125][k%3],[.5,.85,1.1][k//3%3]) for k,c in enumerate(cases(seed+i,[i],n))]
def batch(pool,s,jobs):
    path=Path(s+'.jsonl')
    start=len(path.read_text().splitlines()) if path.exists() else 0
    with path.open('a') as f:
        for n,r in enumerate(pool.imap(run,jobs[start:]),start+1):
            print(json.dumps(r),file=f,flush=True)
            if n%36==0 or n==len(jobs):print(s,n,len(jobs))
def jobs(ids,seed,n):
    for i in ids:
        row=int(lib.nearest(no.geom_feature(i))[0]) if i>32 else i-1
        for k,c in enumerate(scenes(i,seed,n)):
            for j,a in enumerate(candidates(row)):yield i,k,c,j,a
if __name__=='__main__':
    with mp.get_context('spawn').Pool(8) as pool:
        batch(pool,'train',list(jobs(range(1,33),126000,9)))
        batch(pool,'test',list(jobs(no.NOVEL_IDS,128000,9)))
