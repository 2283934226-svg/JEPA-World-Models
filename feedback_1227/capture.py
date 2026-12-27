from lab import *
if __name__=='__main__':
    rows=list(map(json.loads,open('train.jsonl')))
    jobs=[(x['obj'],x['seed'],x['case'],x['j'],x['steps']) for x in rows]
    old=np.load('../robustness_1227/images.npz')
    X=old['x'].copy();n=old['n']
    sensor=np.zeros((len(rows),4,2),dtype='float32')
    with mp.get_context('spawn').Pool(10,initializer=init) as pool:
        for k,(r,x,h,s) in enumerate(pool.imap(episode,jobs)):
            assert all(r[q]==rows[k][q] for q in ['a','passed','reason','max_overlap_mm','rgb','max_relative_slip_mm'])
            assert h==n[k] and len(s)==h-1,(k,h,n[k],s)
            if not np.array_equal(X[k],x):print('delta',k,np.abs(X[k].astype(float)-x).mean(),np.abs(X[k].astype(float)-x).max())
            X[k]=x
            if s:sensor[k,1:h]=s
            if (k+1)%12==0:
                msg=f'Training replay | synced RGB + slip + contact force  {k+1}/288'
                print(msg);Path('status').write_text(msg)
    assert np.isfinite(sensor).all()
    np.savez('signals.npz',x=X,n=n,sensor=sensor)
