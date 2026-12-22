from task import *
from learn import restore,choose,inputs,A
while not Path('chosen.jsonl').exists():time.sleep(1)
nets,ms=restore()
t=Task()
def decide(data,c,f):
    b=data.body(f.body)
    sense=[*b.xpos,*b.xquat,c.upward,len(c.points),*data.qvel[:3],float(f.estimate or 0),*data.joint('pen_free').qvel]
    x=inputs([sense],[t.goal.tolist()])
    start=time.perf_counter()
    t.plan=int(choose(nets,x,ms).argmax())
    t.ms=(time.perf_counter()-start)*1000
    a=A[t.plan]
    return .026+.025*np.tanh(1.1+a[4]),(a[7],a[8]),(a[9],a[6],a[5]*.001)
t.trial.choose_drop=decide
recs=list(map(json.loads,Path('chosen.jsonl').read_text().splitlines()))
same=0;ok=0
try:
    with open('online.jsonl','w') as f:
        for i,job in enumerate(jobs(913275,60,[baseact])):
            t.plan=0;t.ms=None
            r=run(job,t)
            r.update(a=A[t.plan],inference=t.ms)
            same+=int(r['a']==recs[i]['a'] and r['reason']==recs[i]['reason'])
            ok+=r['passed']
            print(json.dumps(r),file=f,flush=True)
            if (i+1)%10==0:print('在线决策',i+1,'通过',ok,'动作和判定一致',same)
finally:t.camera.close()
