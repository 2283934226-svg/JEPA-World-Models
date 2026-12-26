from controls import *
test=list(map(json.loads,open('test.jsonl')))
assert len(test)==288
orders=json.load(open('source_order.json'))
with open('source_results.csv','w') as f:
    w=csv.writer(f);w.writerow(['shape','source','action','n','first','overlap','top2'])
    for name in [*orders,'ALL']:
        g=[r for r in test if r['shape']==name or name=='ALL']
        pairs=[(r,g[k+orders[r['shape']]['order'][0]],g[k+orders[r['shape']]['order'][1]]) for k,r in enumerate(g) if k%4==0]
        row=[name,orders[name]['source'] if name in orders else '',orders[name]['order'][0] if name in orders else '',len(pairs),sum(a['passed'] for _,a,b in pairs),sum(a['reason']=='penetration limit' for _,a,b in pairs),sum(a['passed'] or b['passed'] for _,a,b in pairs)]
        print(row);w.writerow(row)
for name in ('train','test'):
    a=list(map(json.loads,open(name+'.jsonl')))
    counts=collections.Counter((r['mu'],r['actual_mu']) for r in a);print(name,counts)
    assert all(b==None or abs(a-b)<1e-6 for a,b in counts)
    for i in set(x['obj'] for x in a):
        assert len(set((x['mass'],x['mu']) for x in a if x['obj']==i))==9
