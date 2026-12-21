"""Reconstruct online action choices, and record live samples and autonomous trials."""
from vision_angle import Vision, ROOT, np, json, LABELS, load, choose, ANGLES
from export_wide import Recorder, export
import argparse


class CameraRecorder(Recorder,Vision):
    def draw(self,phase,snap,worst):
        self.title = self.heading
        return super().draw(phase,snap,worst)


def training_samples(rows,model):
    # Reconstruct the pre-update bandit state for each shown training episode.
    centers,final_counts,final_totals = model
    counts,totals = np.zeros_like(final_counts),np.zeros_like(final_totals)
    rng = np.random.default_rng(81731)
    for k in range(18):
        group = rows[k*36:(k+1)*36]
        assert len(group)==36
        current = centers,counts.copy(),totals.copy()
        for r in group:
            assert r["stage"]==f"TRAIN {k+1}/18"
            noise = rng.normal(0,.13-.005*k,len(ANGLES))
            profile,arm,p = choose(np.array(r["features"]),current,"train",noise)
            assert (profile,arm)==(r["profile"],r["arm"])
            np.testing.assert_allclose(r["params"],p)
            if r["shown"]:
                yield r,current,"train",noise
            counts[profile,arm] += 1
            totals[profile,arm] += .9*float(r["passed"])+.1*np.clip((r["reward"]+2)/5.7,0,1)
    np.testing.assert_array_equal(counts,final_counts)
    np.testing.assert_allclose(totals,final_totals)


def record(task,selected):
    for r,model,mode,noise in selected:
        case = LABELS.index(r["shape"]),np.array(r["spawn"]),np.array(r["target"])
        task.view.azimuth = r["params"][10]+145
        task.view.lookat[:] = [0,.03,.085]
        task.view.distance,task.view.elevation = .56,-20
        label = "AUTO" if mode=="auto" else r["stage"]
        check = task.episode((case,model,mode,noise),label)
        assert (check["tilt"],check["passed"])==(r["tilt"],r["passed"])
        print(label,r["shape"],check["tilt"],check["reason"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training",action="store_true")
    args = parser.parse_args()
    model = load()
    rows = list(map(json.loads,(ROOT/"rollouts.jsonl").open()))
    if args.training:
        selected = list(training_samples(rows,model))
        name = "training.webm"
    else:
        batches = [[r for r in rows if r["stage"]==stage] for stage in ("vertical","horizontal","auto")]
        assert all(len(b)==140 for b in batches)
        for triplet in zip(*batches):
            assert all(all(r[k]==triplet[0][k] for k in ("spawn","target","shape","features")) for r in triplet)
            for r in triplet:
                if r["passed"]:
                    assert r["max_overlap_mm"]<=.5 and r["max_relative_slip_mm"]<=6
                    assert r["external_support_ms"]==0 and r["placement_error_mm"]<=33
        selected = [(r,model,"auto",None) for r in batches[-1][:14]]
        name = "auto.webm"
    export(CameraRecorder(),ROOT/name,lambda task: record(task,selected))
