import collections
from distances import *
from pathlib import Path
def read(f):
    with open(f+'.csv') as p:return list(csv.DictReader(p))
def mean(g,k):return np.mean([float(r[k]) for r in g])
def med(g,k):return np.median([float(r[k]) for r in g])
tot=[]; pairs=[];grp=[]
for split in ['old','new']:
    rows=list(map(json.loads,open('closed_'+split+'.jsonl')))
    assert len(rows)==432
    picks=[]
    for s in SEEDS:
        block=[r for r in rows if r['train_seed']==s]
        assert len(block)==144
        for i,(a,b) in enumerate(zip(block[::2],block[1::2])):
            assert a['ix']==b['ix']==i and a['mode']=='visual' and b['mode']=='feedback'
            assert all(a[k]==b[k] for k in ['j','a','shape','rgb','mass','mu','order','slot'])
            assert a['plans'][0]==b['plans'][0] and a['signals'][:2]==b['signals'][:2]
            assert all(not r['passed'] or r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<33 for r in (a,b))
            changed=not np.allclose(a['steps'],b['steps'])
            pairs.append(dict(split=split,seed=s,ix=i,shape=a['shape'],action=a['j'],reached=int(len(a['ms'])>1),changed=int(changed),visual=int(a['passed']),feedback=int(b['passed']),vis_reason=a['reason'],fb_reason=b['reason'],vis_depth=a['max_overlap_mm'],fb_depth=b['max_overlap_mm']))
        for mode in ['visual','feedback']:
            g=[r for r in block if r['mode']==mode]
            tot.append(dict(split=split,seed=s,mode=mode,wins=sum(r['passed'] for r in g),over=sum(r['max_overlap_mm']>.5 for r in g),reached=sum(len(r['ms'])>1 for r in g),decision_ms=np.median([sum(r['ms']) for r in g]),success_s=med([r for r in g if r['passed']],'sim'),slip_mm=med([r for r in g if r['airborne_ms']],'max_relative_slip_mm'),error_mm=med([r for r in g if r['placement_error_mm'] is not None],'placement_error_mm')))
    sub=[a for a in pairs if a['split']==split]
    for v,f in [(0,1),(1,0),(1,1),(0,0)]:
        cand=[r for r in sub if r['visual']==v and r['feedback']==f and r['changed']]
        if cand and len(picks)<2:picks.append([cand[0]['ix'],cand[0]['seed']])
    Path(split+'_picks.json').write_text(json.dumps(picks))
    print(split,picks,collections.Counter((r['visual'],r['feedback']) for r in sub),sum(r['reached'] for r in sub),sum(r['changed'] for r in sub))
    for arm in ['fixed','random']:
        a=[r for r in read('order_effect') if r['arm']==arm and r['split']==split]
        b=[r for r in read('distance_summary') if r['arm']==arm and r['order']=='shuffled' and r['split']==split]
        stat=dict(split=split,arm=arm,stable_all24=sum(int(r['stable_all24']) for r in a),changed_fraction=mean(a,'changed_fraction'),mean_wins_24=mean(a,'all24_avg_wins'),rho=mean(b,'spearman'),auc=mean(b,'auc'),paired_auc=mean(b,'paired_auc'))
        print(stat);grp.append(stat)
save('feedback_summary',tot);save('paired_results',pairs);save('key_metrics',grp)
