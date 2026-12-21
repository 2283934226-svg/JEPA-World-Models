"""Tune release height on fresh cases. Keep all grasp and collision settings fixed."""
from side_grasp import BASE, ROOT, WIDE, np, json, mp, init, run, cases


def main(pool):
    start = np.load(ROOT/"horizontal.npy")
    trials = cases(19870,[WIDE],8)
    candidates = [start.copy() for _ in range(12)]
    for index,p in enumerate(candidates):
        p[9] = np.arctanh(((index+1)*.003-.026)/.025)
    results = pool.map(run,[(case,p) for p in candidates for case in trials],chunksize=1)
    def score(rows):
        return sum(r["passed"] for r in rows),float(np.mean([r["reward"] for r in rows]))
    scores = [score(results[j:j+8]) for j in range(0,len(results),8)]
    print(scores,flush=True)
    best = candidates[max(range(len(scores)),key=scores.__getitem__)]
    np.save(ROOT/"release.npy",best)
    print("lowering",.026+.025*np.tanh(best[9]),flush=True)
    tests = cases(20727,[WIDE],20)
    jobs = [(case,p) for p in [BASE,start,best] for case in tests]
    rows = pool.map(run,jobs,chunksize=1)
    counts = [score(rows[j:j+20])[0] for j in range(0,len(rows),20)]
    print(counts,flush=True)
    report = dict(validation=scores,seed=20727,order=["top","side","adjusted_side"],passed=counts,rows=rows)
    (ROOT/"release.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    with mp.get_context("spawn").Pool(10,initializer=init) as pool:
        main(pool)
