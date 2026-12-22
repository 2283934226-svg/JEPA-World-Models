import json,csv,collections
from pathlib import Path
groups=json.load(open('selected.json'))
rows=[json.loads(l) for l in open('fresh.jsonl')]
assert len(rows)==720
for i in range(120):
 for g in groups.values():
    assert g[i]==rows[i*6+g[i]['plan']]
with open('paired.csv','w') as f:
 keys='index shape plan passed reason max_overlap_mm max_relative_slip_mm placement_error_mm'.split()
 w=csv.writer(f);w.writerow(['method',*keys])
 for method,g in groups.items():
    w.writerows([[method,*[x.get(k,'') for k in keys]] for x in g])
for shape in [None,'wide_cylinder']:
 ids=[i for i in range(120) if not shape or rows[i*6]['shape']==shape]
 print(shape,len(ids),'feasible',sum(any(r['passed'] for r in rows[6*i:6*i+6]) for i in ids))
 for m,g in groups.items():
    print(m,collections.Counter(g[i]['reason'] for i in ids))
 for method in ('V4','fixed'):
    print(method,'->V5',collections.Counter((groups[method][i]['passed'],groups['V5'][i]['passed']) for i in ids))
