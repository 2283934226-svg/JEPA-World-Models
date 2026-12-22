import json,statistics as st,collections
def rows(n):return list(map(json.loads,open(n+'.jsonl')))
te=rows('test')
for name,r in [('原版',te[::5]),('训练最佳固定',te[2::5]),('策略',rows('chosen')),('在线',rows('online'))]:
    print(name,len(r),collections.Counter(x['reason'] for x in r))
    print('通过中位时间',st.median([x['elapsed'] for x in r if x['passed']]) if any(x['passed'] for x in r) else '-')
    print('重量',[(g,sum(x['passed'] for x in r if x['mass_g']==g)) for g in [12,16,22]])
c=rows('chosen')
print('配对',collections.Counter((x['passed'],y['passed']) for x,y in zip(te[::5],c)))
print('超限来源',collections.Counter(x['collision'] for x in c if x['collision']))
print('至少一种成功',sum(any(x['passed'] for x in te[i:i+5]) for i in range(0,len(te),5)))
print('在线推理中位毫秒',st.median([x['inference'] for x in rows('online')[1:] if x['inference']]))
