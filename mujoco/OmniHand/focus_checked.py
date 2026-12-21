"""Focused search on the two weakest training shapes, followed by a fresh paired test."""
from refine_checked import (mp, initialize, rollout, constant_policy, OUT, np, actors,
                            cases, load, save, LABELS, json)

FOCUS = OUT.parent/"focused"
SHAPES = [3, 5]


def main(pool):
    FOCUS.mkdir(exist_ok=True)
    policy = actors()
    load(policy, OUT)
    best = np.column_stack([actor.weights[-6:] for actor in policy])
    rng = np.random.default_rng(901)
    valid = cases(902, SHAPES, 10)
    scores = [(-1, -100)]*2
    history = []
    path = FOCUS/"rollouts.jsonl"
    cache = {}
    if path.exists():
        with path.open() as previous:
            for row in map(json.loads, previous):
                cache.setdefault(row["stage"], []).append(row)
    with path.open("a") as log:
        def run(label, jobs):
            if label in cache:
                rows = cache[label]
                if len(rows) != len(jobs):
                    raise ValueError(f"Incomplete batch {label}")
                for row, (p, (i, spawn, goal), _, _) in zip(rows, jobs):
                    assert np.allclose(row["spawn"], spawn) and np.allclose(row["target_mm"], goal*1000)
                    assert np.allclose(row["samples"][0], p[0].weights[3+(i if i<6 else i-6)])
                return rows
            rows = pool.map(rollout, jobs, chunksize=1)
            for (r, decisions), job in zip(rows, jobs):
                r.update(stage=label,spawn=job[1][1].tolist(),samples=[d[1].tolist() for d in decisions])
                log.write(json.dumps(r)+"\n")
            log.flush()
            return [r for r,d in rows]

        def validate(label, candidates):
            jobs = [(constant_policy(params),c,0.,0) for params in candidates for c in valid]
            rows = run(label, jobs)
            for j,params in enumerate(candidates):
                for k,i in enumerate(SHAPES):
                    group = rows[j*20+k:(j+1)*20:2]
                    score = sum(r["passed"] for r in group),float(np.mean([r["reward"] for r in group]))
                    if score > scores[k]:
                        best[i] = params[i]
                        scores[k] = score
            save(constant_policy(best),FOCUS)
            history.append([label,scores.copy()])
            print(label,scores,flush=True)

        transfer = best.copy()
        transfer[SHAPES] = best[[0,2]]
        validate("start",[best.copy(),transfer])
        mean = best.copy()
        spread = np.array([.49,.43,.48,.43,.34,.34,.36,.48,.48,.55])
        for epoch in range(7):
            candidates = rng.normal(mean,spread,(48,6,10))
            candidates[:,[0,1,2,4]] = best[[0,1,2,4]]
            candidates[:16,SHAPES] = rng.normal(best[SHAPES],spread*.5,(16,2,10))
            tests = cases(930+epoch, SHAPES,48)
            rows = run(f"search-{epoch}",[(constant_policy(candidates[n//2]),c,0.,0) for n,c in enumerate(tests)])
            values = np.array([r["reward"] for r in rows]).reshape(-1,2)
            elite = candidates[np.argsort(-values,axis=0)[:8],SHAPES]
            mean[SHAPES] = .25*mean[SHAPES]+.75*elite.mean(axis=0)
            spread = np.maximum(.075,spread*.86)
            proposals = [mean.copy()]
            for params in elite[:2]:
                p = best.copy()
                p[SHAPES] = params
                proposals.append(p)
            validate(f"validate-{epoch}", proposals)

        tests = cases(9391,range(8),15)
        report = {"seed":9391,"trials_per_shape":15,"validation":history}
        for label,p in [("refined",policy),("focused",constant_policy(best))]:
            rows = run(label,[(p,c,0.,0) for c in tests])
            counts = {s:sum(r["passed"] for r in rows if r["shape"]==s) for s in LABELS}
            report[label] = dict(counts=counts,total=sum(counts.values()),
                                 worst_rgb_mm=max(r["rgb_error_mm"] for r in rows))
            print(label,report[label],flush=True)
        (FOCUS/"evaluation.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(12,initializer=initialize) as pool:
        main(pool)
