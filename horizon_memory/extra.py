from analysis import *
def csvread(p):return list(csv.DictReader(open(p+'.csv')))
a=read('near')
assert len(a)==864 and len(set((x['mode'],x['ix'],x['train_seed']) for x in a))==864
refs={(x['mode'],x['ix'],x['train_seed']):x for x in read('closed_new')}
near=[]
for m in sorted(set(x['mode'] for x in a)):
    for group in ['all','curved']:
        pairs=[(r,refs[m,r['ix'],r['train_seed']]) for r in a if r['mode']==m and (group=='all' or curved(r))]
        assert all(x['j']==y['j'] and x['shape']==y['shape'] for x,y in pairs)
        near.append(dict(group=group,mode=m,near_wins=sum(x['passed'] for x,y in pairs),full_wins=sum(y['passed'] for x,y in pairs),**contrast('near','full',pairs)))
save('near_scores',near)
br=csvread('branch_scores');b=[]
for m in modes[1:]:
    x=[r for r in br if r['mode']==m]
    b.append(dict(mode=m,N=len(x),wins=sum(int(r['win']) for r in x),top3=sum(int(r['top3']) for r in x),mixed=sum(bool(r['auc']) for r in x),auc=avg([float(r['auc']) for r in x if r['auc']])))
save('branch_summary',b)
fore=[]
for s in ['old','new','repeat','stable']:
    d=csvread('forecast_'+s)
    for g,m,h in sorted(set((x['group'],x['mode'],int(x['horizon'])) for x in d)):
        a=[x for x in d if (x['group'],x['mode'],int(x['horizon']))==(g,m,h)]
        count=lambda k:sum(int(r[k]) for r in a)
        pool=lambda k,n:round(sum(float(r[k]) for r in a)/count(n),4) if count(n) else ''
        fore.append(dict(split=s,group=g,mode=m,ms=h,N=count('N'),mae=pool('total','N'),moving=count('moving'),moving_mae=pool('moving_total','moving')))
save('forecast',fore)
for s in ('new','old','repeat','stable'):
 rows=read('closed_'+s)
 assert all(r['trace']==[] or all(q[0]==80*k-400 for k,q in enumerate(r['trace'])) for r in rows)
 if s=='repeat':
    check={x['ix']:x for x in read('branches') if x['option']==0}
    assert all(x['passed']==check[x['ix']]['passed'] and x['max_overlap_mm']==check[x['ix']]['max_overlap_mm'] for x in rows if x['mode']=='fixed')
