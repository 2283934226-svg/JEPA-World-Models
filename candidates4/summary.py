from pathlib import Path
import json,itertools,csv,collections
root=Path(__file__).resolve().parent
data=[json.loads(p.read_text()) for p in sorted((root.parent/'counter3/raw').glob('*.json'))]
hard={d['id'] for d in data if not any(r['ok'] for r in d['rows'])}
assert len(hard)==62
actions='wait160 rollMinus rollSlow waitRoll ease support swap swapRoll side inward cross rotate'.split()
rows=[json.loads(p.read_text()) for p in sorted((root/'results').glob('*.json'))]
print('episodes',len(rows))
for r in rows:
 assert r['id'] in hard
 if r['name'] in actions[:6]:assert r['same'] and r['state']==data[r['id']]['rows'][0]['state']
W={a:{r['id'] for r in rows if r['name']==a and r['ok']} for a in actions}
def union(t):return set().union(*(W[a] for a in t))
print('post, pre, union',*[len(union(t)) for t in [actions[:6],actions[6:],actions]])
print('remaining',sorted(hard-union(actions)))
risk=collections.Counter(r['name'] for r in rows if r['risk'])
for a in actions:print(a,len(W[a]),risk[a])
if len(rows)!=744:quit()
assert len({(r['id'],r['name']) for r in rows})==744
with open(root/'coverage.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','object','pose','mass_g','mu','old6','post6','pre6','union','new_wins'])
 for d in data:
    i=d['id'];w.writerow([i,d['obj'],d['pose'],*d['scene'][-2:],int(i not in hard),*[int(i in union(t)) if i in hard else '' for t in (actions[:6],actions[6:])],int(i not in hard or i in union(actions)),' '.join(a for a in actions if i in W[a])])
with open(root/'budget.csv','w') as f:
 w=csv.writer(f);w.writerow(['pool','budget','rescued','actions'])
 for name,t in [('post',actions[:6]),('pre',actions[6:]),('all',actions)]:
    for k in range(1,7):
        best=max(itertools.combinations(t,k),key=lambda x:(len(union(x)),-sum(risk[a] for a in x)))
        print(name,k,len(union(best)),best)
        w.writerow([name,k,len(union(best)),' '.join(best)])
for shape in ('oval','cap'):
 ids={d['id'] for d in data if d['obj'].startswith(shape)}
 print(shape,len(ids-hard),len(ids&union(actions[:6])),len(ids&union(actions[6:])),len(ids&union(actions)))
for n in [12,20,30]:
 ids={r['id'] for r in rows if r['ok'] and r['peakN']<=n}
 print('peak cap',n,len(ids))
