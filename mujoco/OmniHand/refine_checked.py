"""Parallel simulation, per-shape search and residual PPO, with separate test seeds."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import json
import multiprocessing as mp
from time import monotonic
from train_checked import (Task, actors, cases, save, load, DIRECTORY, LABELS,
                           SEEN, NOVEL, np)

OUT = DIRECTORY / "refined"


def initialize():
    global task
    task = Task()


def rollout(job):
    policy, case, noise, seed = job
    return task.episode(policy, case, np.random.default_rng(seed) if noise else None, noise)


def constant_policy(params):
    policy = actors()
    policy[0].weights[3:] = params[:, :7]
    policy[1].weights[6:] = params[:, 7:]
    return policy


def run(pool, args):
    start = monotonic()
    rng = np.random.default_rng(args.seed)
    valid = cases(args.seed+100, SEEN, 6)
    best = np.zeros((6, 10))
    scores = [(-1, -100.)]*6
    chosen = [""]*6
    log = (OUT/"rollouts.jsonl").open("w")

    def batch(label, jobs):
        results = pool.map(rollout, jobs, chunksize=1)
        for job, (row, decisions) in zip(jobs, results):
            _, (shape, spawn, _), noise, seed = job
            row.update(stage=label, spawn=spawn.tolist(), sigma=noise, seed=seed,
                       samples=[d[1].tolist() for d in decisions])
            log.write(json.dumps(row)+"\n")
        log.flush()
        print(round(monotonic()-start), label, sum(r["passed"] for r,_ in results), "/", len(jobs), flush=True)
        return results

    def select(label, params):
        policy = constant_policy(params)
        rows = batch("validation-"+label, [(policy,c,0.,0) for c in valid])
        for i in SEEN:
            group = rows[i::6]
            score = sum(r["passed"] for r,_ in group), float(np.mean([r["reward"] for r,_ in group]))
            if score > scores[i]:
                best[i] = params[i]
                scores[i], chosen[i] = score, label
        save(constant_policy(best), OUT)
        print("valid", [s[0] for s in scores], chosen, flush=True)

    select("reference", best.copy())
    mean = best.copy()
    spread = np.tile([.36,.35,.32,.32,.25,.25,.21,.34,.34,.38],(6,1))
    for k in range(4):
        samples = rng.normal(mean, spread, size=(24,6,10))
        samples[0] = best
        tests = cases(args.seed+200+k, SEEN, 24)
        jobs = [(constant_policy(samples[n//6]),c,0.,0) for n,c in enumerate(tests)]
        rows = batch(f"search-{k}", jobs)
        rewards = np.array([r["reward"] for r,_ in rows]).reshape(-1,6)
        order = np.argsort(-rewards, axis=0, kind="stable")
        elite = samples[order[:5], np.arange(6)]
        mean = .7*elite.mean(axis=0)+.3*mean
        spread = np.maximum(.07, .55*spread+.45*elite.std(axis=0))
        select(f"elite-{k}", elite[0])
        select(f"mean-{k}", mean)

    # Fit independent shape offsets while keeping the feedback controller fixed.
    for k in range(5):
        sigma = .12-.015*k
        policy = constant_policy(best)
        jobs = [(policy,c,sigma,int(rng.integers(2**31))) for c in cases(args.seed+300+k,SEEN,16)]
        rows = batch(f"ppo-{k}", jobs)
        proposal = best.copy()
        for i in SEEN:
            for j, columns in enumerate((slice(0,7),slice(7,10))):
                samples = [(r["reward"],d[j]) for r,d in rows[i::6] if len(d)>j]
                if len(samples)<2:
                    continue
                returns, decisions = zip(*samples)
                actor = actors()[j]
                actor.weights = best[i,columns][None,:].copy()
                actor.update([(np.ones(1),s,m) for _,s,m in decisions], np.array(returns), sigma)
                proposal[i,columns] = actor.weights[0]
        select(f"ppo-{k}", proposal)
    initial = actors()
    load(initial, DIRECTORY)
    report = dict(seed=args.seed, chosen=chosen, validation=scores)
    for name, policy in [("reference",actors()), ("first_ppo",initial), ("refined",constant_policy(best))]:
        tests = cases(args.seed+1000, range(8), 10)
        rows = batch("test-"+name, [(policy,c,0.,0) for c in tests])
        counts = {s:sum(r["passed"] for r,_ in rows if r["shape"]==s) for s in LABELS}
        report[name] = dict(counts=counts, seen=sum(counts[LABELS[i]] for i in SEEN),
                            novel=sum(counts[LABELS[i]] for i in NOVEL),
                            worst_rgb_mm=max(r["rgb_error_mm"] for r,_ in rows))
        print(name,report[name],flush=True)
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2))
    log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=421)
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with mp.get_context("spawn").Pool(args.workers, initializer=initialize) as pool:
        run(pool,args)
