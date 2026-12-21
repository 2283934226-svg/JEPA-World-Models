"""Replay the first matched test per geometry and check paired rollout records."""
from multi_side import DIR, ORDER, np, json, LABELS
from export_side import SideRecorder, export


def sample(task):
    task.view.lookat[:] = [0,.03,.075]
    task.view.distance,task.view.elevation = .57,-18
    with (DIR/"rollouts.jsonl").open() as stream:
        trials = [r for r in map(json.loads,stream) if r["stage"] in ("overhead","horizontal")]
    assert len(trials)==280
    rows = trials[140:]
    for a,b in zip(trials[:140],rows):
        assert a["stage"]=="overhead" and b["stage"]=="horizontal"
        assert all(a[key]==b[key] for key in ("shape","spawn","target"))
        assert b["params"][11]==90
        for r in (a,b):
            if r["passed"]:
                assert r["max_overlap_mm"]<=.5 and r["max_relative_slip_mm"]<=6
                assert r["external_support_ms"]==0 and r["placement_error_mm"]<=33
    for i in ORDER:
        r = rows[i]
        assert r["shape"]==LABELS[i]
        params = np.array(r["params"])
        task.view.azimuth = params[10]+145
        case = i,np.array(r["spawn"]),np.array(r["target"])
        row = task.run((case,params),"SIDE")
        assert row["passed"]==r["passed"]
        print(row["shape"],row["reason"],flush=True)


if __name__=="__main__":
    export(SideRecorder(),DIR/"multi.webm",sample)
