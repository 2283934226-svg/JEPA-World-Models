s=open('../jepa-v6/learn.py').read()
s=s[:s.index('    C=scenes')]+'''    C=scenes(s);rows=[]
    for suffix,count in [('',6),('-extra',4)]:
        f=Path(s+suffix+'.jsonl')
        while not f.exists() or f.read_bytes().count(b'\\n')<len(C)*count:time.sleep(.5)
        rows.extend(map(json.loads,f.read_text().splitlines()))
    rows.sort(key=lambda x:(x['index'],x['plan']))
'''+s[s.index('    z=t.zeros'):]
s=s.replace('n//6','n//10').replace('n%6','n%10').replace('10*6','10*10').replace('6*k','10*k').replace('-1,6)','-1,10)').replace('len(tr)//6','len(tr)//10').replace('*6+t.arange(6)','*10+t.arange(10)').replace('3,21','3,24').replace('32,21','32,24').replace('13:]=','13:21]=').replace('    return rows,z,u','''        z[n,10]=(r['est']-52)/20
        u[n,:,21:]=t.tensor(p[18:]/[5,1.4,.045])
    return rows,z,u''').replace('jepa-v5/v5','jepa-v6/v6').replace('(0,8)','(0,3)').replace('V5 weights loaded | new wrist features','V6 loaded | awaiting validation').replace('v6.pt\',weights_only=True)\nfor m','v7.pt\',weights_only=True)\nfor m').replace("'v6.pt'","'v7.pt'").replace('/20 |','/36 |').replace('t.manual_seed(760010)','t.manual_seed(770010)')
s=s[:s.index('groups={f')]+'''groups={f'P{j}':r[j::10] for j in range(10)}
groups['V7']=choose(r,plans)
fixed=max(range(10),key=lambda j:score(tr[j::10]))
by_d={d:max(range(10),key=lambda j:score([x for x in tr[j::10] if x['diameter']==d])) for d in [50,56,62,68]}
groups['RGB_table']=choose(r,[by_d[min(by_d,key=lambda d:abs(d-x['est']))] for x in r[::10]])
print('training best',fixed,by_d)
with open('scores.csv','w') as f:
    w=csv.writer(f);w.writerow(['method','all_72','overlap','50mm','56mm','62mm','68mm','35g','75g','125g','mu045','mu08','mu115'])
    for method,g in groups.items():
        row=[method,score(g)[0],-score(g)[1]]+[sum(x['passed'] for x in g if x[key]==v) for key,vals in [('diameter',[50,56,62,68]),('mass',[35,75,125]),('mu',[.45,.8,1.15])] for v in vals]
        w.writerow(row);print(row)
Path('summary.txt').write_text('V7 test: '+str(score(groups['V7'])[0])+'/72   |   best training plan P'+str(fixed)+': '+str(score(groups['P'+str(fixed)])[0])+'/72    |   Q closes viewer')
print('V7 complete | epoch',ck['epoch'])
'''
open('learn.py','w').write(s)
