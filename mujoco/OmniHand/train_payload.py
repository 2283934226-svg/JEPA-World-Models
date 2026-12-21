"""Optimize a shared contact-feedback law on mixed payloads. No true mass input."""
from payload import ROOT,mp,init,run,np,json,scenarios,cases,LEVELS,NAMES
from collections import Counter


def score(rows):
    # Strict passes dominate. Use geometry and slip only to break ties.
    costs=[r["max_relative_slip_mm"]*.08+r["max_overlap_mm"]+
           (r["peak_tilt_deg"]*.18 if r["shape"]=="teacup" else 0) for r in rows if r["passed"]]
    return sum(r["passed"] for r in rows),-float(np.mean(costs)) if costs else -1000.


def report(rows):
    out={}
    for i,levels in enumerate(LEVELS):
        out[NAMES[i]]={}
        for g in levels:
            group=[r for r in rows if r["shape"]==NAMES[i] and r["mass_g"]==g]
            out[NAMES[i]][g]=dict(Counter(r["reason"] for r in group))
    return out


def train(pool):
    ROOT.mkdir(exist_ok=True)
    rng=np.random.default_rng(98416)
    training=[(c,float(rng.uniform(*bounds))) for i,bounds,n in
              [(0,(74,169),7),(1,(12,22),4),(2,(35,120),4)] for c in cases(98420+i,[i],n)]
    # Include near-rim conditions in tuning.
    training.extend((c,168.5) for c in cases(98425,[0],3))
    params=[[.0,.0,.0009,.0],[.025,.018,.0009,.1],[-.02,.02,.001,.25]]
    params.extend(rng.uniform([-.055,-.04,.0002,.0],[.085,.055,.0017,.5],(12,4)).tolist())
    with (ROOT/"tuning.jsonl").open("w") as log:
        def compare(label,samples,gains):
            jobs=[(c,g,p) for p in gains for c,g in samples]
            rows=pool.map(run,jobs,chunksize=1)
            for job,r in zip(jobs,rows):
                r.update(stage=label,gains=job[-1])
                log.write(json.dumps(r)+"\n")
            log.flush()
            scores=[score(rows[i:i+len(samples)]) for i in range(0,len(rows),len(samples))]
            print(label,scores,flush=True)
            return [gains[j] for j in sorted(range(len(scores)),key=scores.__getitem__,reverse=True)]
        best=compare("search",training,params)
        valid=scenarios(98440,[[79,118,160,168],[13,21],[40,115]],3)
        selected=compare("validation",valid,best[:4])[0]
    (ROOT/"gains.json").write_text(json.dumps(selected))
    print("gains",selected,flush=True)
    tests=scenarios(98461,LEVELS,10)
    result=dict(seed=98461,gains=selected,repeats=10)
    for mode,gains in [("fixed",None),("feedback",selected)]:
        rows=pool.map(run,[(c,g,gains) for c,g in tests],chunksize=1)
        (ROOT/(mode+".json")).write_text(json.dumps(rows))
        result[mode]=report(rows)
        print(mode,result[mode],flush=True)
    (ROOT/"evaluation.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    with mp.get_context("spawn").Pool(10,initializer=init) as pool:
        train(pool)
