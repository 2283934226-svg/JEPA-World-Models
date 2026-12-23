from search import *
import json, os
v=np.array(json.load(open('policy.json'))['front'])
def init():
    global task
    task=Wrist(2)
    task.trial.drop_bias=float(os.environ['DROP_BIAS'])
    task.grip_floor=float(os.environ['GRIP_FLOOR'])
def run(job):
    return trial(task,job[0],job[1])
if __name__=='__main__':
    for b in [0.008,0.012]:
        for gf in [0.3,0.5,0.7]:
            os.environ['DROP_BIAS']=str(b);os.environ['GRIP_FLOOR']=str(gf)
            with mp.get_context('spawn').Pool(8,initializer=init) as pool:
                rows=list(pool.imap(run,[(scene(93600,k),v) for k in range(15)]))
            strict=sum(r['passed'] for r in rows)
            pen=sum(r['reason']=='penetration limit' for r in rows)
            placed=sum(r['both_placed'] for r in rows)
            carry=sum(r['both_carry']>=880 for r in rows)
            hold=sum(r['reason']=='hold criteria' for r in rows)
            print(f'bias {b} gf {gf}: strict={strict} carry={carry} placed={placed} hold={hold} pen={pen}', flush=True)
