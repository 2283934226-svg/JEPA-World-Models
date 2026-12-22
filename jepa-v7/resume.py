from collect import *
if __name__=='__main__':
    with mp.get_context('spawn').Pool(7) as pool:
        for s in ['train','valid','test']:
            for suf,plans in [('-extra',range(6,10)),('',range(6))]:
                jobs=[(i,c,j) for i,c in enumerate(scenes(s)) for j in plans]
                path=Path(s+suf+'.jsonl')
                path.touch()
                rows=list(map(json.loads,path.read_text().splitlines()))
                for r,(i,c,j) in zip(rows,jobs):assert r['index']==i and r['plan']==j
                with path.open('a') as f:
                    for n,r in enumerate(pool.imap(run,jobs[len(rows):]),len(rows)+1):
                        print(json.dumps(r),file=f,flush=True)
                        if n%12==0:print(s+suf,n,'/',len(jobs))
