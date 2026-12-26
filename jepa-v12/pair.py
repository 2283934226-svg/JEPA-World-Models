from search import *
if __name__=='__main__':
    policy=json.load(open('../jepa-v11/policy.json'))
    with mp.get_context('spawn').Pool(3,initializer=init) as pool:
        r=batch(pool,'pair',[(scene(93600,k),policy['front']) for k in range(15)])
        prior=list(map(json.loads,open('../jepa-v11/test_original.jsonl')))[::7]
        for i,(a,b) in enumerate(zip(prior,r)):
            assert a['spawn']==b['spawn'] and a['target']==b['target'] and a['v']==b['v']
            print(i,a['reason'],b['reason'],a['max_overlap_mm'],b['max_overlap_mm'])
