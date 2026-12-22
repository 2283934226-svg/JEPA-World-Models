from pathlib import Path
from collections import Counter
import json,csv,statistics
for split,N in [('train',72),('valid',36),('test',72)]:
    rows=sorted([json.loads(l) for suf in ['','-extra'] for l in open(split+suf+'.jsonl')],key=lambda x:(x['index'],x['plan']))
    assert len(rows)==N*10
    for k,r in enumerate(rows):
        assert (r['index'],r['plan'])==divmod(k,10)
        assert all(r[key]==rows[k//10*10][key] for key in ['diameter','est','mass','mu','spawn','target','rgb'])
        assert r['actual_mu'] in (None,r['mu'])
        if r['passed']: assert r['actual_mu']==r['mu'] and r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<=33 and not r['external_support_ms']
    print(split,'coverage',sum(any(x['passed'] for x in rows[k:k+10]) for k in range(0,len(rows),10)))
ep,plans=json.load(open('testplans.json'))
picked=[rows[10*i+j] for i,j in enumerate(plans)]
with open('selected.csv','w') as f:
    w=csv.writer(f);keys='diameter est mass mu actual_mu plan passed reason max_overlap_mm max_relative_slip_mm placement_error_mm'.split()
    w.writerow(['scene',*keys,'approach_deg','roll_close','roll_carry','pitch_carry'])
    for i,r in enumerate(picked):
        angles={(a[0],a[1]):a[2:4] for a in r['joints']}
        w.writerow([i+1,*[r.get(k) for k in keys],r['params'][11],angles.get(('Close',0),[None])[0],*angles.get(('Carry',0),[None,None])])
print('plans',Counter(plans),'outcomes',Counter(x['reason'] for x in picked))
print('diameter MAE',statistics.mean(abs(x['diameter']-x['est']) for x in picked))
print('moving',sum(bool(x['params'][18]) for x in picked))
