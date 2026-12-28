from motion import *
group=os.getenv('GROUP','test')
G=835211 if group=='train' else 835522
J=[0,1,3,4,5,7,8,11,12,13,15,19]
# Base library fixed across all subjects
A=expand.menu(40)
def play(task,display=None):
    i,k,j=task;c=scenes(i,G,9)[k];e=lab.setup(i);e.window=None;e.prepare(c)
    if display:e.window=e;e.caption=display;e.view.azimuth=A[j,10]+125
    r=run(e,c,j,[[0.,0.],[0.,0.]],title=display,pose=A[j])
    sv=e.servo
    return dict(i=i,k=k,j=j,shape=no.ALL_NAMES[i],ok=int(r['passed']),risk=int(r['reason']=='penetration limit'),phase=e.trial.probe_phase if r['reason']=='penetration limit' else '',reason=r['reason'],future=sv.x[-1][:18].tolist() if sv.x else None,at=len(sv.x),first=sv.first,peak=r['max_overlap_mm'],slip=r['max_relative_slip_mm'],error=r.get('placement_error_mm'),time=e.trial.data.time)
if __name__=='__main__':
    jobs=[(i,k,j) for k in ([0,2,4,6,8] if group=='train' else range(9)) for i in range(33,41) for j in J]
    with mp.get_context('spawn').Pool(11,initializer=lab.init) as pool,open(group+'.jsonl','w') as f:
        for n,r in enumerate(pool.imap(play,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if n%12==0:status(f'{group} | Simulation {n}/{len(jobs)} | Cyan thumb, yellow fingers, red overlap')
