import sys,os,time,json
from pathlib import Path
import multiprocessing as mp
here=Path(__file__).resolve().parent
v3=here.parent/'hand-test/v3'
sys.path[:0]=[str(v3),'/home/user/mujoco/OmniHand']
import train_checked as tc
from watch_optimized import Movie,OUT,scenarios,LEVELS,np,export,Optimized
import torch
sys.path.insert(0,str(here.parent/"Fast-JEPA/training"))
os.chdir(v3)
from learn import restore,choose,inputs,A
os.chdir(here)
torch.set_num_threads(1)
jobs=scenarios(17334,LEVELS,10)+scenarios(17934,[[169],[12,16,22],[]],10)
ref=json.loads((OUT/'selected.json').read_text())
tests=tc.cases(231,tc.SEEN,5)+tc.cases(237,tc.NOVEL,5)
hist=json.loads((tc.DIRECTORY/'evaluation.json').read_text())
arch=hist['trained_seen']['rows']+hist['trained_novel']['rows']
def setup():
    global nets,ms,policy,small,large
    os.chdir(v3)
    nets,ms=restore()
    os.chdir(here)
    small=tc.Task()
    large=Optimized()
    policy=tc.actors()
    tc.load(policy,tc.DIRECTORY)
def trial(job,show=None):
    suite,i,mode=job
    big=suite=='heavy'
    t=show if show is not None else (large if big else small)
    tr=t.trial
    tr.elapsed=0;tr.speed=(750,900)
    out=dict(suite=suite,index=i+1,mode=mode,plan=None)
    c=jobs[i][0] if big else tests[i]
    def decide(data,contact,f):
        name=tr.objects[c[0]]
        b=data.body(name)
        sense=[*b.xpos,*b.xquat,contact.upward,len(contact.points),*data.qvel[:3],float(f.estimate or 0) if f else 0.,*data.joint(name+'_free').qvel]
        x=inputs([sense],[t.goal.tolist()])
        start=time.perf_counter()
        j=int(choose(nets,x,ms).argmax())
        out.update(plan=j,ms=1000*(time.perf_counter()-start))
        a=A[j]
        return .026+.025*np.tanh(out['lower']+a[4]),(a[7],a[8]),(a[9],a[6],a[5]*.001)
    tr.choose_drop=decide if mode=='JEPA' else None
    original=tr.run
    def wrap(*args,**kw):
        fn=kw['placement']
        def place(pos):
            move,h=fn(pos)
            out['lower']=float(np.arctanh((h-.026)/.025))
            return move,h
        kw['placement']=place
        return original(*args,**kw)
    tr.run=wrap
    try:
        if big:
            t.timing=json.loads((OUT/'timing.json').read_text())
            t.label=f'{mode} #{i+1}'
            row=t.trial_run((*jobs[i],np.load(OUT/'offsets.npy')),mode if show else None)
        else:
            row=t.episode(policy,c,title=mode if show else None)[0]
            row.update(spawn=c[1].tolist(),target=c[2].tolist())
    finally:tr.run=original
    return dict(**out,elapsed=tr.elapsed,**row)
if __name__=='__main__':
    with mp.get_context('spawn').Pool(7,initializer=setup) as p:
        for suite,total,old in [('ppo',40,arch),('heavy',180,ref)]:
            order=list(range(total))
            if suite=='heavy':order=[x for i in range(80) for x in (i,80+i,160+i) if x<total]
            J=[(suite,i,m) for i in order for m in ['base','JEPA']]
            with open(suite+'.jsonl','w') as file:
                R=[]
                for n,r in enumerate(p.imap(trial,J),1):
                    R.append(r)
                    print(json.dumps(r),file=file,flush=True)
                    if n%20==0:print(suite,n//2,'/',total,'基线通过',sum(x['passed'] for x in R[::2]),'加 JEPA 通过',sum(x['passed'] for x in R[1::2]),flush=True)
                print('历史判定一致',sum(r['reason']==old[r['index']-1]['reason'] for r in R[::2]),'/',total,flush=True)
