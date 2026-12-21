"""Validate staged pen release independently of grasp selection."""
from optimize_grasp import OUT,Optimized,mp,cases,np,json,report,scenarios,LEVELS

def init():
    global task
    task=Optimized()


def run(job):
    case,g,p,task.release=job
    return task.trial_run((case,g,p))


def main(pool):
    params=np.load(OUT/"offsets.npy")
    plans=[None]+[(n,d,h) for n in [650,950] for d in [-.28,0.,.28] for h in [0.,.018]]
    tests=[(c,[12,16,22][i%3]) for i,c in enumerate(cases(4558,[1],15))]
    rows=pool.map(run,[(c,g,params,plan) for plan in plans for c,g in tests],chunksize=1)
    scores=[]
    for i,plan in enumerate(plans):
        r=rows[i*15:i*15+15]
        scores.append((sum(t["passed"] for t in r),np.mean([t["objective"] for t in r])))
        print(plan,scores[-1],flush=True)
    best=plans[max(range(len(scores)),key=scores.__getitem__)]
    (OUT/"release.json").write_text(json.dumps(dict(plans=plans,scores=scores,selected=best)))
    # Paired, untouched scenes with additional pen and near-rim trials.
    tests=scenarios(74062,LEVELS,10)+scenarios(75100,[[169],[12,16,22],[]],10)
    results=dict(selected=best,seed=[74062,75100])
    for label,p in [("before",None),("after",params)]:
        rows=pool.map(run,[(c,g,p,best) for c,g in tests],chunksize=1)
        (OUT/(label+".json")).write_text(json.dumps(rows))
        results[label]=report(rows)
        print(label,results[label],flush=True)
    (OUT/"paired.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    with mp.get_context("spawn").Pool(12,initializer=init) as pool:
        main(pool)
