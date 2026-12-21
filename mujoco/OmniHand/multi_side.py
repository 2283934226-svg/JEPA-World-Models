"""Matched horizontal and overhead tests using RGB start/goal detection."""
from side_grasp import ROOT, OUT, Side, np, json, cases, mp, init, run, LABELS
from dual_rgb import TRAIN, ITEMS
import argparse

DIR = ROOT/"multi"
TOP = np.load(OUT/"policy.npy")
SIDE = np.load(ROOT/"touchdown.npy")
ORDER = [1,2,4,3,8,5,9,0,7,10,11,6,12,13]
TEST_SEED = 51912


def save(best):
    best[12:] = best[[9,6]]
    np.save(DIR/"pending.npy",best)
    (DIR/"pending.npy").replace(DIR/"policy.npy")


def train(pool):
    DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(51910)
    best = np.tile(SIDE,(14,1))
    scores = [(-1,-100)]*12
    validation = cases(51911,TRAIN,4)
    log = (DIR/"rollouts.jsonl").open("w")

    def batch(label,jobs):
        rows = pool.map(run,jobs,chunksize=1)
        for row in rows:
            row["stage"] = label
            log.write(json.dumps(row)+"\n")
        log.flush()
        print(label,sum(r["passed"] for r in rows),len(rows),flush=True)
        return rows

    def select(label,proposals):
        rows = batch(label,[(c,p[c[0]]) for p in proposals for c in validation])
        for j,p in enumerate(proposals):
            group = rows[j*len(validation):(j+1)*len(validation)]
            for i in TRAIN:
                subset = group[i::12]
                score = sum(r["passed"] for r in subset),float(np.mean([r["reward"] for r in subset]))
                if score>scores[i]:
                    best[i],scores[i] = p[i],score
        save(best)
        print([s[0] for s in scores],flush=True)

    save(best)
    alternate = best.copy()
    alternate[:,:9] = TOP[:,:9]
    alternate[:,10] = 180.
    select("initial",[best.copy(),alternate])
    scale = np.array([.29,.29,.3,.4,.3,.35,.32,.23,.23,0.,0.,0.,12.,.006,.009,.009,0.])
    for epoch in range(3):
        jobs = []
        for c in cases(51200+epoch,TRAIN,12):
            i = c[0]
            p = rng.normal(best[i],scale*(.78**epoch))
            if rng.random()<.6:
                p[10] = rng.choice([135,180,225])
            jobs.append((c,p))
        rows = batch(f"search-{epoch}",jobs)
        candidates = [best.copy(),best.copy()]
        for i in TRAIN:
            top = sorted(rows[i::12],key=lambda r:r["reward"],reverse=True)
            for p,r in zip(candidates,top):
                p[i] = r["params"]
        select(f"validation-{epoch}",candidates)

    tests = cases(TEST_SEED,range(14),10)
    report = dict(seed=TEST_SEED,per_shape=10,held_out=LABELS[12:])
    for label,params in [("overhead",TOP),("horizontal",best)]:
        rows = batch(label,[(c,params[c[0]]) for c in tests])
        counts = {s:sum(r["passed"] for r in rows if r["shape"]==s) for s in LABELS}
        report[label] = dict(counts=counts,total=sum(counts.values()))
        print(report[label],flush=True)
    log.close()
    (DIR/"evaluation.json").write_text(json.dumps(report,indent=2))


def play():
    from mujoco import viewer
    task = Side()
    with viewer.launch_passive(task.trial.model,task.trial.data,show_left_ui=False,show_right_ui=False) as w:
        task.window = w
        w.opt.geomgroup[3]=0
        w.opt.sitegroup[4]=1
        w.cam.lookat[:]=[0,.03,.075]
        w.cam.distance,w.cam.elevation = .57,-18
        seed = 63510
        while w.is_running():
            for case in cases(seed,ORDER,1):
                if not w.is_running():
                    break
                p = np.load(DIR/"policy.npy")[case[0]]
                w.cam.azimuth = p[10]+145
                task.run((case,p),"REPLAY")
            seed += 1
    task.camera.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--play",action="store_true")
    if parser.parse_args().play:
        play()
    else:
        with mp.get_context("spawn").Pool(11,initializer=init) as pool:
            train(pool)
