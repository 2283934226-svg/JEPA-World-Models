from search import *
if __name__=='__main__':
    orig=list(map(json.loads,open('test_original.jsonl')))
    with mp.get_context('spawn').Pool(8,initializer=init) as pool:
        rows=batch(pool,'test',[(scene(93600,i//7),x['v']) for i,x in enumerate(orig)])
    assert all(a[k]==b[k] for a,b in zip(rows,orig) for k in ['spawn','target','mu','v'])
