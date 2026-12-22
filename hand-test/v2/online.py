"""Select and execute with a fresh rendered observation before each trial."""
from task import *
import model as m
from collections import Counter
def predict(t,c,nets):
    desc=t.observe(c)
    row=dict(xy=t.pickup.tolist()+t.goal.tolist(),features=desc.tolist())
    st=m.states([dict(a=a,**row) for a in m.A])
    start=time.perf_counter()
    j=int(m.scores(nets,st).argmax())
    return j,1000*(time.perf_counter()-start)
if __name__=='__main__':
    ck=m.t.load('ensemble.pt',weights_only=True)
    m.ss,m.sa,m.so=ck['stats']
    nets=[m.network() for w in ck['weights']]
    for net,w in zip(nets,ck['weights']):net.load_state_dict(w)
    t=Task()
    results=[]
    try:
        for i,c in enumerate(cases(641723,[1],48)):
            j,ms=predict(t,c,nets)
            r=run((i,c,[12,16,22][i%3],m.A[j]),t)
            results.append(dict(j=j,ms=ms,**r))
            if (i+1)%8==0:print('online',i+1,'/48',sum(x['passed'] for x in results),'passed')
    finally:t.camera.close()
    Path('online.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in results))
    print('Batch-one CPU planning median milliseconds',np.median([x['ms'] for x in results[1:]]))
