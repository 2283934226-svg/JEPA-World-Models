import json,csv,collections
from pathlib import Path
rows=list(map(json.loads,open('test.jsonl')))
assert len(rows)==144
for a,b in zip(rows[::2],rows[1::2]):
    assert all(a[k]==b[k] for k in ['target','spawn','mass','mu','diameter','params','shift'])
    assert a['gains'][0]==0 and b['gains'][0]>0
    for r in (a,b):
        if r['passed']:assert r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<=33
with open('scores.csv','w') as f:
    w=csv.writer(f);w.writerow(['object','n','baseline','feedback','recovered','lost','penetration','hold_fail','place_fail'])
    for d in [62,68,72,1,2]:
        g=[x for x in rows if x['diameter']==d]
        c=collections.Counter(x['reason'] for x in g[1::2])
        a=[x['passed'] for x in g[::2]];b=[x['passed'] for x in g[1::2]]
        row=[str(d)+'mm' if d>2 else str(d)+' chopstick(s)',len(a),sum(a),sum(b),sum(y and not x for x,y in zip(a,b)),sum(x and not y for x,y in zip(a,b)),c['penetration limit'],c['hold criteria'],c['placement criteria']]
        print(row);w.writerow(row)
