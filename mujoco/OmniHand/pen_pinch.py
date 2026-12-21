"""Targeted fingertip search for the pen, using independent thumb targets."""
from complex_grasp import DIR,run,initialize,mp,cases,np,json
from grasp_checked import TEST_PICK


def search(pool):
    rng=np.random.default_rng(3201)
    jobs=[]
    for case in cases(3202,[1],216):
        yaw=rng.choice([90.,270.])
        q=rng.uniform(1.15,1.48)
        thumb=[rng.uniform(.72,1.12),rng.uniform(-1.2,-.57),rng.uniform(.57,.84)]
        center=np.array([rng.uniform(-.070,-.046),rng.uniform(-.030,.022),
                         .042+.114-.048*(q-1.15)+rng.normal(0,.007)])
        pos=center-TEST_PICK
        p=np.r_[np.zeros(9),1.1,yaw,0.,0.,pos,1.,thumb,q]
        jobs.append((case,(0,p)))
    rows=pool.map(run,jobs,chunksize=1)
    (DIR/"pinch_search.json").write_text(json.dumps(rows))
    ranked=sorted(rows,key=lambda r:(r["reward"],r["opposed_ms"],r["peak_z_mm"]),reverse=True)
    print("initial",sum(r["passed"] for r in rows),ranked[0],flush=True)
    if not any(r["opposed_ms"]>0 for r in rows):
        return
    for epoch in range(3):
        jobs=[]
        for n,c in enumerate(cases(3300+epoch,[1],96)):
            p=np.array(ranked[n%6]["params"])
            scale=.78**epoch
            p[13:16]+=rng.normal(0,[.003,.005,.003])*scale
            p[17:]+=rng.normal(0,[.09,.09,.06,.06])*scale
            jobs.append((c,(0,p)))
        rows=pool.map(run,jobs,chunksize=1)
        ranked=sorted(rows+ranked[:2],key=lambda r:(r["reward"],r["opposed_ms"]),reverse=True)
        print(epoch,sum(r["passed"] for r in rows),ranked[0],flush=True)
    tests=cases(3401,[1],6)
    checks=pool.map(run,[(c,(0,np.array(r["params"]))) for r in ranked[:6] for c in tests],chunksize=1)
    counts=[sum(r["passed"] for r in checks[i:i+6]) for i in range(0,36,6)]
    print("validation",counts,flush=True)
    if max(counts)>0:
        p=ranked[int(np.argmax(counts))]["params"]
        actions=json.loads((DIR/"actions.json").read_text())
        actions[1]=[0,p]
        (DIR/"pinch.json").write_text(json.dumps(actions))
        results=pool.map(run,[(c,(0,np.array(p))) for c in cases(3402,[1],12)],chunksize=1)
        (DIR/"pinch_test.json").write_text(json.dumps(results))
        print("pen test",sum(r["passed"] for r in results))


if __name__=="__main__":
    with mp.get_context("spawn").Pool(10,initializer=initialize) as pool:
        search(pool)
