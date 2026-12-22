import sys,json,time
from pathlib import Path
sys.path.insert(0,'/home/user/mujoco/OmniHand')
import train_checked as tc
import multiprocessing as mp
import numpy as np
tests=tc.cases(231,tc.SEEN,5)+tc.cases(237,tc.NOVEL,5)
val=tc.cases(131,tc.SEEN,2)
training=sum([tc.cases(31+start,tc.SEEN,4) for start in range(0,216,24)],[])
# Fixed normalized residual library, same actuator mapping and scripted primitives as train_checked.
options=np.array([[0.]*10,
[0,0,0,0,0,0,0,0,0,.70],
[0,0,-.19,0,0,0,.12,0,0,.62],
[.12,.1,-.1,.06,-.05,0,.16,0,0,.82],
[-.15,-.09,.1,-.08,.08,.06,.10,0,0,.52],
[.04,-.15,-.22,.12,0,-.1,-.07,0,0,.84]])
def init():
    global task
    task=tc.Task()
class Fixed:
    def __init__(self,a):self.a=a
    def act(self,obs,*args):return self.a,None
def run(job,t=None,title=None):
    case,j,idx=job
    if t is None:t=task
    a=options[j]
    tr=t.trial
    traces=[]
    def sense(label,step,steps,last,delta,data):
        if label in ['Carry','Release'] and step==0:
            b=data.body(tr.objects[case[0]])
            traces.append([*b.xpos,*b.xquat,last.upward,len(last.points)])
    tr.feedback=sense
    r,_=t.episode((Fixed(a[:7]),Fixed(a[7:])),case,title=title)
    return dict(index=idx+1,plan=int(j),trace=traces,spawn=case[1].tolist(),target=case[2].tolist(),**r)
def batch(pool,label,C,J):
    with open(label+'.jsonl','w') as f:
        for i,r in enumerate(pool.imap(run,[(case,j,i) for i,(case,j) in enumerate(zip(C,J))]),1):
            print(json.dumps(r),file=f,flush=True)
            if not i%36 or i==len(C):print(label,i,'/',len(C),flush=True)
if __name__=='__main__':
    rng=np.random.default_rng(700031)
    # Each of six actions tried six times per training shape.
    choices=np.stack([rng.permutation(np.tile(np.arange(6),6)) for _ in range(6)],1).ravel()
    with mp.get_context('spawn').Pool(7,initializer=init) as p:
        batch(p,'pure_train',training,choices)
        # Observe camera target without disclosing test outcomes to the learner.
        t=tc.Task()
        obs=[]
        for i,spawn,target in val+tests:
            tr=t.trial;tr.model.site('goal').pos[:2]=target
            tr.setup(tc.TEST_PICK+[0,0,.156],tc.TEST_OPEN,body=tc.NAMES[i],offset=spawn)
            obs.append((t.camera.locate(tr.data)*1000).tolist())
        t.camera.close()
        Path('observations.json').write_text(json.dumps(obs))
