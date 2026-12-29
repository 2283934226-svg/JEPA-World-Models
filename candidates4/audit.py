from pathlib import Path
import csv,json,collections,statistics
root=Path(__file__).resolve().parent
def read(t):return [json.loads(p.read_text()) for p in sorted((root/t).glob('*.json'))]
val=read('validation');cap=read('capsule');main=read('results')
print(len(val),len(cap))
wins={r['id'] for r in cap if r['ok']}
print('capsule',wins,[(r['id'],r['name'],round(r['peakN'],1),r['peak_phase']) for r in cap if r['ok']])
print('hits',collections.Counter(r['hit'] for r in main if r['risk']))
if len(val)!=72 or len(cap)!=130:quit()
with open(root/'validation.csv','w') as f:
 w=csv.writer(f);w.writerow(['case','obj','pose','mass','mu','old6','new6','union10','old_under12','new_under12','old_overlaps','new_overlaps'])
 for d in val:
    r=d['rows'];a=r[:6];b=[r[0],r[3],*r[6:]]
    assert len(r)==10 and len({v['state'] for v in a})==1
    w.writerow([d['id'],d['obj'],d['pose'],*d['scene'][-2:],*[max(v['ok'] for v in x) for x in (a,b,r)],*[max(v['ok']*(v['peakN']<=12) for v in x) for x in (a,b)],*[sum(v['risk'] for v in x) for x in (a,b)]])
for shape in ['','oval','cap']:
 rows=[r for r in csv.DictReader(open(root/'validation.csv')) if r['obj'].startswith(shape)]
 print(shape,len(rows),{k:sum(int(r[k]) for r in rows) for k in list(rows[0])[5:]})
for j in range(10):
 r=[d['rows'][j] for d in val];print(r[0]['a'],sum(v['ok'] for v in r),sum(v['risk'] for v in r),round(statistics.median(v['peakN'] for v in r),1))
with open(root/'all_new.csv','w') as f:
 fields='id obj name config pose state ok reason slip peak error time peakN risk phase hit'.split()
 w=csv.DictWriter(f,fieldnames=['pool']+fields,extrasaction='ignore');w.writeheader()
 for pool,rr in [('first',main),('second',cap)]:
    for r in rr:w.writerow(dict(r,pool=pool))
