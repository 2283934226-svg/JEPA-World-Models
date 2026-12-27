import control as C
from control import *
import mujoco as mj
def prepare():
    init_models()
    e=lab.env;tr=e.trial;setup0=tr.setup
    def rotated(*args,**kw):
        setup0(*args,**kw)
        q=tr.data.joint(tr.objects[e.obj]+'_free')
        dims=np.array(no.ALL_ITEMS[e.obj][2])
        j=int(dims.argmin());assert j<2
        q.qpos[2]=.035+dims[j]
        q.qpos[3:]=np.array([1,j,1-j,0])/(2**.5)
        mj.mj_forward(tr.model,tr.data)
    tr.setup=rotated
    for r in C.plans.values():r['pose_check']=True
if __name__=='__main__':
    assert SPLIT=='new'
    jobs=[(i,s,m) for i in range(72) if i%8 in (5,7) for s in SEEDS for m in RUNS]
    with mp.get_context('spawn').Pool(6,initializer=prepare) as pool,open('closed_stable.jsonl','w') as f:
        for idx,r in enumerate(pool.imap(job,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if idx%27==0:print(idx,len(jobs))
