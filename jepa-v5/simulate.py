import sys
sys.path.insert(0,'../paired-run')
import pure
from pure import *
def library():
    p=tc.actors()
    tc.load(p,tc.DIRECTORY/'focused')
    expert=np.tanh(np.column_stack([a.weights[-6:] for a in p]))
    base=[]
    for i in range(6):
        r=expert[i]
        a=np.repeat(r[None],6,0)
        # Keep the archived expert, adjust approach, finger closure and transport offsets.
        a[1,7:9]=0
        a[2,7:]=[0,0,.72]
        a[3,2]-=.12;a[3,6]+=.08
        a[4,2]+=.12;a[4,6]-=.08
        a[5,7:9]*=.5;a[5,9]=.3
        base.append(np.clip(a,-1,1))
    return np.array(base)
L=library()
def category(i):return i if i<6 else tc.OBJECTS[i-1][4]
def run4(job):
    c,j,n=job
    pure.options=L[category(c[0])]
    return pure.run(job)
seeds={'train':(750013,range(8),24),'valid':(750014,range(8),6),'fresh':(750015,range(8),15)}
def scenes(split):return tc.cases(*seeds[split])
def batch(pool,label):
    C=scenes(label)
    with open(label+'.jsonl','w') as f:
        for i,r in enumerate(pool.imap(run4,[(c,j,i) for i,c in enumerate(C) for j in range(6)]),1):
            print(json.dumps(r),file=f,flush=True)
            if i%48==0:print(label,i,'/',len(C)*6,flush=True)
if __name__=='__main__':
    print('各类基线参数',L[:,0,:])
    np.save('actions.npy',L)
    with mp.get_context('spawn').Pool(10,initializer=pure.init) as p:
        for name in seeds:batch(p,name)
