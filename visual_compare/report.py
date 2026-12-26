from lab import *
import csv,hashlib
from collections import Counter
def read(p):return list(map(json.loads,Path(p+'.jsonl').read_text().splitlines()))
def save(p,rows):
    with open(p+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
x=read('test');tr=read('train');po=read('on_policy')
assert len(x)==576 and len(tr)==len(po)==288
assert sorted((r['obj'],r['case'],r['rgb']) for r in tr)==sorted((r['obj'],r['case'],r['rgb']) for r in po)
assert not set(r['obj'] for r in tr+po)&set(r['obj'] for r in x)
assert all(len(np.unique(menu(i),axis=0))==4 for i in TRAIN+TEST)
for r in x+tr+po:
    assert r['actual_mu'] is None or abs(r['actual_mu']-r['mu'])<1e-6
    assert not r['passed'] or (r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<33)
names=list(dict.fromkeys(r['method'] for r in x))
assert len(names)==8
for k,r in enumerate(x):
    assert r['method']==names[k%8]
    assert all(r[key]==x[k//8*8][key] for key in ['obj','case','spawn','target','mass','mu','rgb'])
    assert np.allclose(menu(r['obj'])[r['j']],r['a'])
    if r['method']=='NN':assert r['j']==nearest_id(r['obj'])
    if r['method']=='Fixed':assert r['j']==0
assert len({(r['obj'],r['case']) for r in x})==72
def q(v,p=50):return round(float(np.percentile(v,p)),3) if v else ''
def stats(name,g):
    sl=[r['max_relative_slip_mm'] for r in g if r['airborne_ms']>0]
    pe=[r['placement_error_mm'] for r in g if r['placement_error_mm'] is not None]
    ms=[sum(r['ms']) for r in g]
    okay=sum(r['passed'] for r in g);over=sum(r['max_overlap_mm']>.5 for r in g)
    return dict(method=name,n=len(g),wins=okay,success_pct=round(okay*100/len(g),1),over=over,over_pct=round(over*100/len(g),1),slip_n=len(sl),slip_mm=q(sl),slip_p95=q(sl,95),placement_n=len(pe),placement_mm=q(pe),placement_p95=q(pe,95),decision_ms=q(ms),decision_p95=q(ms,95),sim_s=q([r['sim'] for r in g]),wall_s=q([r['wall'] for r in g]),wall_p95=q([r['wall'] for r in g],95),success_sim_s=q([r['sim'] for r in g if r['passed']]),success_wall_s=q([r['wall'] for r in g if r['passed']]),failed_wall_s=q([r['wall'] for r in g if not r['passed']]))
groups={name:x[i::8] for i,name in enumerate(names)}
s=[stats(n,g) for n,g in groups.items()];save('summary',s)
save('by_shape',[dict(shape=no.ALL_NAMES[i],**stats(n,[r for r in g if r['obj']==i])) for i in TEST for n,g in groups.items()])
save('paired',[dict({k:v for k,v in r.items() if k not in ['plans','ms','a','steps','rgb','target','spawn']},calls=len(r['ms']),decision_ms=sum(r['ms'])) for r in x])
full=groups['Fast-JEPA']
save('contrasts',[dict(reference=n,full_only=sum(a['passed'] and not b['passed'] for a,b in zip(full,g)),reference_only=sum(b['passed'] and not a['passed'] for a,b in zip(full,g)),different_grasp=sum(a['j']!=b['j'] for a,b in zip(full,g))) for n,g in groups.items()])
print('calls',Counter(len(r['ms']) for r in full))
for r in s:print(r['method'],r['wins'],r['over'],r['decision_ms'])
highlights=[]
for ok in [True,False]:
    for ref in ['Open-loop','NN','MLP','PPO']:
        opts=[(a,b) for a,b in zip(full,groups[ref]) if a['passed']==ok and b['passed']!=ok]
        if not opts:continue
        a,b=max(opts,key=lambda v:(v[0]['obj'] not in [z['obj'] for z in highlights],len(v[0]['ms']),v[0]['mass']))
        for z in (a,b):highlights.append(dict(z,caption=f"{z['method']}  | replay #{z['case']+1}   P{z['j']}"))
if not highlights:highlights=[dict(z,caption='Fast-JEPA replay') for z in full[:8]]
Path('highlights.jsonl').write_text(''.join(json.dumps(z)+'\n' for z in highlights))
status(f"Test replay   |   Fast-JEPA {s[-1]['wins']}/72    NN {s[1]['wins']}/72    MLP {s[3]['wins']}/72    PPO {s[2]['wins']}/72")
Path('done').touch()
