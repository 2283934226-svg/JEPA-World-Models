from controls import *
if __name__=='__main__':
    rate=rates(list(map(json.loads,open('train.jsonl'))))
    plans={}
    for i in no.NOVEL_IDS:
        src=source(i)
        if max(rate[src,j][0] for j in range(4)):
            use=src
        else:
            use=next(int(r)+1 for r in lib.nearest(no.geom_feature(i),32) if lib.meta[int(r)]['kind_idx']==lib.meta[src-1]['kind_idx'] and max(rate[int(r)+1,j][0] for j in range(4))>=3)
        j=max(range(4),key=lambda j:rate[use,j])
        plans[i]=(use,j)
        print(no.ALL_NAMES[i],no.ALL_NAMES[use],j)
    Path('fallback_plan.json').write_text(json.dumps(plans))
    with mp.get_context('spawn').Pool(5) as pool:
        # independent confirmation, two policies paired on identical resets
        batch(pool,'confirm',[(i,k,c,j,candidates(s-1)[j]) for i in no.NOVEL_IDS for k,c in enumerate(scenes(i,132000,9)) for s,j in [(source(i),0),plans[i]]])
    r=list(map(json.loads,open('confirm.jsonl')))
    with open('confirm.csv','w') as f:
        w=csv.writer(f);w.writerow(['shape','method','n','pass','overlap'])
        for obj in [*no.NOVEL_IDS,None]:
            g=[x for x in r if not obj or x['obj']==obj]
            for j,label in enumerate(['original_order','recalibrated']):
                a=g[j::2];row=[no.ALL_NAMES[obj] if obj else 'ALL',label,len(a),sum(x['passed'] for x in a),sum(x['reason']=='penetration limit' for x in a)]
                print(row);w.writerow(row)
