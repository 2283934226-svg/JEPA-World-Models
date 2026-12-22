import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'/home/user/mujoco/OmniHand')
from optimize_grasp import OUT,Optimized,cases,np,json,mp,Monitor
from watch_optimized import Movie,export
from time import monotonic
plans=[(530,0,0),(650,-.28,0),(650,.28,0),(650,0,.006),(950,-.28,.006),(950,.28,.006)]
scenes=cases(21711,[1],48)+cases(71923,[1],20)
original=Monitor.__call__
def capture(self,label,step,steps,c,d,data):
    original(self,label,step,steps,c,d,data)
    if label=='Release' and step in [0,steps//2]:
        b=data.body(self.body)
        self.samples=getattr(self,'samples',[])+[[*b.xpos,*b.xquat,*data.qpos[:3],c.upward,c.overlap,len(c.points),*data.ctrl]]
Monitor.__call__=capture
class Select:
    def execute(self,*args):
        self.trial.release_plan=plans[self.plan]
        return super().execute(*args)
class Sim(Select,Optimized):pass
class Film(Select,Movie):pass
def init():
    global task
    task=Sim()
def run(job,t=None):
    t=task if t is None else t
    i,j=job
    t.timing=json.loads((OUT/'timing.json').read_text())
    t.plan=j
    t.label=f'Fast-JEPA | case {i} plan {j}'
    r=t.trial_run((scenes[i],[12,16,22][i%3],np.load(OUT/'offsets.npy')),t.label if isinstance(t,Film) else None)
    return dict(i=i,j=j,obs=getattr(t.trial.feedback,'samples',[]),goal=t.goal.tolist(),**r)
def video(t):
    t.view.lookat[:]=[0,.035,.08]
    t.view.distance,t.view.elevation,t.view.azimuth=.54,-30,375
    for job in json.load(open('examples.json')):
        r=run(job,t)
        print(job,r['reason'],flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:export(Film(),Path('replay.webm'),video)
    else:
        start=monotonic()
        with mp.get_context('spawn').Pool(8,initializer=init) as pool,open('trials.jsonl','w') as f:
            for n,r in enumerate(pool.imap(run,[(i,j) for i in range(len(scenes)) for j in range(len(plans))]),1):
                print(json.dumps(r),file=f,flush=True)
                if n==1 or n%24==0:print(f'MuJoCo {n}/408   {monotonic()-start:.1f}s',flush=True)
