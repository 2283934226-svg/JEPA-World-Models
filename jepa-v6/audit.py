import json,csv,statistics
from collections import Counter
for split,count in [('train',60),('valid',20),('test',50),('confirm',60)]:
    r=list(map(json.loads,open(split+'.jsonl')))
    assert len(r)==count*6
    for i in range(count):
        g=r[6*i:6*i+6]
        assert all(x['index']==i and x['spawn']==g[0]['spawn'] and x['target']==g[0]['target'] for x in g)
    assert all(x['max_overlap_mm']<=.5 and x['max_relative_slip_mm']<=6 and x['placement_error_mm']<=33 and x['external_support_ms']==0 for x in r if x['passed'])
    if split in ['test','confirm']:
        groups={str(r[j]['plan']):r[j::6] for j in range(6)}
        if split=='test':
            ep,p=json.load(open('testplans.json'));groups['V6']=[r[6*i+j] for i,j in enumerate(p)]
        with open(split+'-wide.csv','w') as f:
            w=csv.writer(f);w.writerow(['method','n','pass','overlap_failures','median_wrist_change_to_close_deg','median_slip_pass_mm','median_error_pass_mm'])
            for name,g in groups.items():
                a=[x for x in g if x['shape']=='wide_cylinder'];b=[x for x in a if x['passed']]
                m=lambda k:round(statistics.median(x[k] for x in b),3)
                swing=statistics.median(x['roll'][1][1]-x['roll'][0][1] for x in a if len(x['roll'])>=2)
                w.writerow([name,len(a),len(b),sum(x['reason']=='penetration limit' for x in a),round(swing,2),m('max_relative_slip_mm'),m('placement_error_mm')])
        for first,second in [('1','2'),('1','3'),('1','4')]+([('75_static','4')] if split=='confirm' else []):
            print(split,first,second,Counter((x['passed'],y['passed']) for x,y in zip(groups[first],groups[second]) if x['shape']=='wide_cylinder'))
