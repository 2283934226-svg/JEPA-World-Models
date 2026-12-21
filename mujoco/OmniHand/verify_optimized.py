"""Audit matched evaluations and compare per-shape results without pooling scenarios."""
from optimize_grasp import OUT,np,json,NAMES
from collections import Counter

if __name__=="__main__":
    sets=[json.loads((OUT/(mode+".json")).read_text()) for mode in ("reference","selected")]
    assert len(sets[0])==len(sets[1])==180
    for pair in zip(*sets):
        a,b=pair
        for key in ("spawn","target","mass_g","shape","features","match"):
            assert a[key]==b[key], key
        if a["shape"]=="asymmetric":
            assert a==b
        for row in pair:
            if row["passed"]:
                assert row["max_overlap_mm"]<=.5 and row["max_relative_slip_mm"]<=6
                assert row["external_support_ms"]==0 and row["placement_error_mm"]<=33
                assert not row.get("rim_risk",False) and row.get("upright",True)
                assert row["opposed_ms"]>=.8*row["airborne_ms"] and row["airborne_ms"]>=880
    for k,rows in zip(["reference","selected"],sets):
        print(k,sum(r["passed"] for r in rows))
        for i,s in enumerate(NAMES[:3]):
            group=[r for r in rows if r["shape"]==s]
            print(s,Counter(r["reason"] for r in group))
            if i==0:
                print("Mean peak tilt",np.mean([r["peak_tilt_deg"] for r in group]))
            if i==1:
                print("Median opposed ms",np.median([r["opposed_ms"] for r in group]))
    print("Paired outcomes",Counter((a["passed"],b["passed"]) for a,b in zip(*sets)))
