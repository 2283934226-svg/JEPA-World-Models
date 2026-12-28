from guard import *
def test(z):
    n,task=z
    r,x=episode(task,explore(91025+n))
    return x,np.array([v[6:] for v in r['trace']])/SCALE if len(x) else []
if __name__=='__main__':
    jobs=[(i,k,j) for i in range(33,41) for k in range(9) for j in [3,19]]
    xx=[];ids=[];aa=[]
    with mp.get_context('spawn').Pool(8,initializer=lab.init) as pool:
        for n,(x,a) in enumerate(pool.imap(test,enumerate(jobs))):
            if len(x):xx.extend(x);aa.extend(a);ids.extend([n]*len(x))
    np.savez_compressed('held.npz',x=xx,ids=ids,a=aa,jobs=jobs)
