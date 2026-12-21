"""Fixed wrist inclination and matched side-entry experiments."""
from dual_rgb import Dual, OUT, WIDE, np, mj, cases, json, ITEMS, LABELS
import multiprocessing as mp
from pathlib import Path

ROOT = OUT/"side"
BASE = np.load(OUT/"policy.npy")[WIDE]


class Side(Dual):
    def orient(self,pick,rotation,p,i):
        self.soft_land = len(p)>16 and bool(p[16])
        t = self.trial
        tilt,roll = np.deg2rad(p[11:13])
        c,s = np.cos(tilt),np.sin(tilt)
        rx = np.array([[1.,0,0],[0,c,s],[0,-s,c]])
        a,b = np.cos(roll),np.sin(roll)
        rz = np.array([[a,-b,0],[b,a,0],[0,0,1.]])
        yaw = np.eye(3)
        yaw[:2,:2] = rotation
        frame = yaw @ rx @ rz
        palm = frame @ np.diag([1.,-1.,-1.])
        q = np.empty(4)
        mj.mju_mat2Quat(q,palm.ravel())
        t.model.body_quat[t.wrist] = q
        t.model.jnt_axis[self.xyz] = palm
        center = np.r_[.85*self.pickup,.035+ITEMS[i][3]]
        pick = center + frame @ (yaw.T @ (pick-center))+yaw @ p[13:16]
        if self.window:
            self.title = f"{LABELS[i]} | tilt {p[11]:.0f} deg | roll {p[12]:+.0f} deg | yaw {p[10]:.0f} deg"
        return pick,frame[:,2]*.156


def init():
    global task
    task = Side()


def run(job):
    return task.run(job)


def search(pool):
    ROOT.mkdir(exist_ok=True)
    rng = np.random.default_rng(724)
    start = np.r_[BASE[:9],-1.55,180.,90.,0.,0.,0.,.005]
    spread = np.array([.23,.25,.31,.45,.29,.35,.32,.36,.38,.35,0.,0.,12.,.005,.008,.009])
    valid = cases(722,[WIDE],5)
    best,score = start.copy(),(-1,-100.)
    with (ROOT/"search.jsonl").open("w") as log:
        def batch(stage,jobs):
            rows = pool.map(run,jobs,chunksize=1)
            for r in rows:
                r["stage"] = stage
                log.write(json.dumps(r)+"\n")
            log.flush()
            print(stage,sum(r["passed"] for r in rows),len(rows),flush=True)
            return rows
        mean = start.copy()
        for epoch in range(5):
            draws = rng.normal(mean,spread,(72,16))
            draws[:24] = rng.normal(best,spread*.6,(24,16))
            draws[0] = best
            draws[:,10] = rng.choice([135.,180.,225.],72)
            draws[:24,10] = best[10]
            rows = batch(f"search-{epoch}",list(zip(cases(725+epoch,[WIDE],72),draws)))
            rank = np.argsort([-r["reward"] for r in rows])
            elite = draws[rank[:8]]
            mean = elite.mean(axis=0)
            mean[10:12] = [180.,90.]
            spread *= .82
            proposals = [*elite[:4],mean]
            check = batch(f"validation-{epoch}",[(case,p) for p in proposals for case in valid])
            for j,p in enumerate(proposals):
                group = check[5*j:5*j+5]
                value = sum(r["passed"] for r in group),float(np.mean([r["reward"] for r in group]))
                if value>score:
                    best,score = p.copy(),value
                    np.save(ROOT/"horizontal.npy",best)
            print(score,best,flush=True)


if __name__=="__main__":
    with mp.get_context("spawn").Pool(10,initializer=init) as pool:
        search(pool)
