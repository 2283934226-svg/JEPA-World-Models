import csv,statistics as st
from pathlib import Path
base=Path(__file__).parent
with (base/'summary.csv').open('w') as f:
 w=csv.writer(f)
 w.writerow('seed method n success overlap slip_n slip_median_mm placement_n placement_median_mm scoring_p50_ms scoring_p95_ms agreement_with_V12 win_vs_NN loss_vs_NN'.split())
 for seed in [12601,12602,12603]:
    d=base if seed==12601 else base/str(seed)
    with (d/'paired.csv').open() as p:x=list(csv.DictReader(p))
    assert len(x)==288
    for i in range(0,288,72):
        g=x[i:i+72]
        assert all((a['shape'],a['scene'])==(b['shape'],b['scene']) for a,b in zip(g,x))
        def vals(k):return sorted(float(r[k]) for r in g if r[k])
        fields=[]
        for key in ['slip_mm','placement_mm']:
            z=vals(key);fields.extend([len(z),round(st.median(z),3)])
        ms=vals('score_ms')
        fields.extend([round(st.median(ms),3),round(ms[68],3)] if ms else ['',''])
        w.writerow([seed,g[0]['method'],72,*[sum(int(r[k]) for r in g) for k in ['success','overlap']],*fields,sum(r['action']==v['action'] for r,v in zip(g,x[-72:])),sum(r['success']>b['success'] for r,b in zip(g,x)),sum(r['success']<b['success'] for r,b in zip(g,x))])
