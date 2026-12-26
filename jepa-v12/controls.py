from experiment import *
import csv,collections
def rates(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[r['obj'],r['j']].append(r)
    return {key:(sum(x['passed'] for x in g),-sum(x['reason']=='penetration limit' for x in g),sum(x['reward'] for x in g)) for key,g in groups.items()}
def source(obj):
    return int(lib.nearest(no.geom_feature(obj))[0])+1
def order(rate,i):
    return sorted(range(4),key=lambda j:rate[source(i),j],reverse=True)
if __name__=='__main__':
    tr=list(map(json.loads,open('train.jsonl')))
    assert len(tr)==1152
    rate=rates(tr)
    plans={no.ALL_NAMES[i]:dict(source=no.ALL_NAMES[source(i)],order=order(rate,i)) for i in no.NOVEL_IDS}
    Path('source_order.json').write_text(json.dumps(plans,indent=2))
    print(plans)
    np.save('repaired.npy',np.array([candidates(j) for j in range(32)]))
