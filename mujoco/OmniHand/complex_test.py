"""Paired end-to-end tests of RGB-D controller selection on three compound shapes."""
from complex_grasp import DIR, NAMES, cases, mp, initialize, run, json
from collections import Counter

if __name__=="__main__":
    tests=cases(61092,range(3),20)
    report=dict(seed=61092,trials_per_object=20)
    with mp.get_context("spawn").Pool(10,initializer=initialize) as pool:
        for mode in [None,"final"]:
            rows=pool.map(run,[(c,mode) for c in tests],chunksize=1)
            key=mode or "original"
            report[key]={s:dict(Counter(r["reason"] for r in rows if r["shape"]==s)) for s in NAMES[:3]}
            print(key,report[key],flush=True)
            for r in rows:
                if r["passed"]:
                    assert r.get("upright",True) and r["max_overlap_mm"]<=.5
                    assert r["external_support_ms"]==0 and r["max_relative_slip_mm"]<=6
                    assert r["placement_error_mm"]<=33
            (DIR/(key+"_test.json")).write_text(json.dumps(rows,indent=2))
    (DIR/"paired.json").write_text(json.dumps(report,indent=2))
