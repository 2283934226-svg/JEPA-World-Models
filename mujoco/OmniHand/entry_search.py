"""Optimize time to contact and pen pose using paired multi-weight search."""
from optimize_grasp import OUT,Optimized,mp,cases,np,json,report,scenarios,LEVELS
import argparse


def init():
    global task
    task=Optimized()


def run(job):
    c,m,p,timing=job
    task.timing=timing
    return task.trial_run((c,m,p))


def search(pool):
    rng=np.random.default_rng(894225)
    par=np.load(OUT/"offsets.npy")
    log=(OUT/"entry_search.jsonl").open("w")
    def batch(plans,seed,n):
        jobs=[(c,[12,16,22][j%3],par,t) for t in plans for j,c in enumerate(cases(seed,[1],n))]
        rows=pool.map(run,jobs,chunksize=1)
        for job,r in zip(jobs,rows):
            r["timing"]=job[-1]
            log.write(json.dumps(r)+"\n")
        log.flush()
        groups=[rows[j:j+n] for j in range(0,len(rows),n)]
        return [(sum(r["passed"] for r in g),float(np.mean([r["objective"] for r in g]))) for g in groups]

    baseline=[740,620,0.,0.,0.,0.,0.,0.]
    elite=[baseline]
    score=batch(elite,776331,15)[0]
    chosen=baseline
    print("validation baseline",score,flush=True)
    for epoch in range(3):
        plans=[]
        for k in range(24):
            if epoch==0:
                t=[int(rng.choice([340,420,520])),int(rng.choice([360,460,580])),
                   float(rng.uniform(-1.5,3.5)),0.,0.,0.,0.,0.]
            else:
                parent=elite[k%len(elite)]
                t=[int(np.clip(parent[0]+rng.integers(-55,56),300,650)),
                   int(np.clip(parent[1]+rng.integers(-60,61),320,650)),
                   *rng.normal(parent[2:],[.65,.6,.55,.023,.22,.22]).tolist()]
            plans.append(t)
        scores=batch(plans,772001+epoch,5)
        elite=[plans[i] for i in sorted(range(len(plans)),key=scores.__getitem__,reverse=True)[:4]]
        vals=batch(elite,776331,15)
        for t,v in zip(elite,vals):
            if v>score:
                score,chosen=v,t
        print(epoch,max(scores),vals,chosen,score,flush=True)
        (OUT/"timing.json").write_text(json.dumps(chosen))
    log.close()


def test(pool):
    p=np.load(OUT/"offsets.npy")
    timing=json.loads((OUT/"timing.json").read_text())
    tests=scenarios(17334,LEVELS,10)+scenarios(17934,[[169],[12,16,22],[]],10)
    result=dict(seeds=[17334,17934],timing=timing)
    for k,params in [("reference",None),("selected",p)]:
        rows=pool.map(run,[(c,m,params,timing) for c,m in tests],chunksize=1)
        (OUT/(k+".json")).write_text(json.dumps(rows))
        result[k]=report(rows)
        print(k,result[k],flush=True)
    (OUT/"final.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    with mp.get_context("spawn").Pool(12,initializer=init) as pool:
        search(pool)
        test(pool)
