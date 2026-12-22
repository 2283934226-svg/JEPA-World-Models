import json,csv,collections,statistics
from pathlib import Path
def rows(name):return list(map(json.loads,open(name+'.jsonl')))
def stats():
    summary=[]
    with open('pairs.csv','w',encoding='utf-8-sig') as out:
        w=csv.writer(out)
        w.writerow(['suite','case','shape','mass_g','start_x','start_y','goal_x','goal_y','method','plan','pass','reason','overlap_mm','slip_mm','error_mm'])
        for suite in ('ppo','heavy'):
            R=rows(suite)
            A=R[::2];B=R[1::2]
            assert len(A)==len(B)==(40 if suite=='ppo' else 180)
            C=rows('pure_test') if suite=='ppo' else []
            sets={'base':A,'with_JEPA':B}
            if C:sets['independent_JEPA']=C
            for name,g in sets.items():
                assert len(g)==len(A)
                for x,y in zip(A,g):
                    assert all(x.get(k)==y.get(k) for k in ['index','spawn','target','shape','mass_g','rgb_mm','features'])
                    w.writerow([suite,y['index'],y['shape'],y.get('mass_g',''),*y['spawn'],*y['target'],name,y.get('plan'),int(y['passed']),y['reason'],y['max_overlap_mm'],y['max_relative_slip_mm'],y.get('placement_error_mm','')])
                print(suite,name,collections.Counter(x['reason'] for x in g),collections.Counter((x['passed'],y['passed']) for x,y in zip(A,g)),collections.Counter(x['plan'] for x in g))
                print('changes',[(x['index'],x['shape'],y['passed']) for x,y in zip(A,g) if y['passed']!=x['passed']])
            for shape in dict.fromkeys(x['shape'] for x in A):
                summary.append([suite,shape,sum(x['shape']==shape for x in A)]+[sum(x['passed'] for x in g if x['shape']==shape) for g in sets.values()])
    with open('by_shape.csv','w',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['suite','shape','N','baseline','with_JEPA','independent_JEPA']);w.writerows(summary)
    print(summary)
if __name__=='__main__':stats()
