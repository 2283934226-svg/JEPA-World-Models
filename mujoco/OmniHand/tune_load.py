"""Conservative feedback search with new validation and held-out paired evaluation."""
from train_payload import ROOT,mp,init,run,np,json,scenarios,LEVELS,report,score

FINAL=ROOT/"refined"


def main(pool):
    FINAL.mkdir(exist_ok=True)
    candidates=[[0,0,z,0] for z in [.00045,.0009]]+[
        [f,t,.0007,.18] for f,t in [(-.005,-.006),(-.008,-.011),
        (0,-.009),(.006,0),(.012,.006),(-.006,.004),(.006,-.009),(-.01,0)]]
    trials=scenarios(68440,[[74,121,154,164,169],[13,21],[48,110]],3)
    jobs=[(c,m,p) for p in candidates for c,m in trials]
    rows=pool.map(run,jobs,chunksize=1)
    scores=[]
    for i,p in enumerate(candidates):
        group=rows[i*len(trials):(i+1)*len(trials)]
        # Prioritize robust performance on cups, then all-object performance.
        cups=[r for r in group if r["shape"]=="teacup"]
        scores.append((sum(r["passed"] for r in cups),*score(group)))
        print(p,scores[-1],flush=True)
    best=candidates[max(range(len(scores)),key=scores.__getitem__)]
    (FINAL/"search.json").write_text(json.dumps(dict(candidates=candidates,scores=scores,rows=rows)))
    (FINAL/"gains.json").write_text(json.dumps(best))
    print("selected",best,flush=True)
    tests=scenarios(68715,LEVELS,10)
    summary=dict(seed=68715,gains=best,repeats=10)
    for mode,p in [("fixed",None),("feedback",best)]:
        results=pool.map(run,[(c,m,p) for c,m in tests],chunksize=1)
        (FINAL/(mode+".json")).write_text(json.dumps(results))
        summary[mode]=report(results)
        print(mode,summary[mode],flush=True)
    (FINAL/"evaluation.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    with mp.get_context("spawn").Pool(10,initializer=init) as pool:
        main(pool)
