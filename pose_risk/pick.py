import numpy as np,json
pred=np.load('scores.npz');keys=np.load('test.npz')['keys'];chosen=[]
for name in pred.files:
    m,s=name.split('_')
    for ix,p in enumerate(pred[name].reshape(-1,12,2)):
        for w in [0.,.35]:
            idx=(p[:,0]-w*p[:,1]).argmax()
            i,k,j=keys[ix*12+idx].tolist()
            chosen.append(dict(method=m,seed=int(s),i=i,k=k,j=j,pr=float(p[idx,1]),ps=float(p[idx,0]),w=w))
json.dump(chosen,open('choices.json','w'))
