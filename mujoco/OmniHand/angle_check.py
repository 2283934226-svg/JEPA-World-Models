"""Compare yaw alone on identical wide-cylinder test cases, without updating weights."""
from dual_rgb import OUT, WIDE, initialize, rollout, cases, np, json
import multiprocessing as mp

if __name__ == "__main__":
    offsets = np.load(OUT/"policy.npy")[WIDE]
    tests = cases(9051,[WIDE],12)
    jobs = [(case,np.r_[offsets[:10],angle]) for angle in (-60,-35,-15,0,15,35,60)
            for case in tests]
    with mp.get_context("spawn").Pool(8,initializer=initialize) as pool:
        rows = pool.map(rollout,jobs,chunksize=1)
    counts = {}
    for r in rows:
        angle = int(r["params"][-1])
        counts[angle] = counts.get(angle,0)+int(r["passed"])
    report = dict(seed=9051,trials_per_angle=len(tests),passed=counts,rows=rows)
    (OUT/"angles.json").write_text(json.dumps(report,indent=2))
    print(counts)
