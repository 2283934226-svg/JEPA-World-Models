"""Post-primary replication. Same models, new worlds, no model selection."""
from generate import sample, simulate
from evaluate import SOURCE, OOD, METHODS, METRICS, MODELS, get_preds, measure, write
import numpy as np

def main():
    rng=np.random.default_rng(42006)
    usual=(.5,2.)
    heavy=(2.15,3.3)
    low=(.02,.09)
    normal=(20.,20.)
    stiff=(30.,36.)
    specs=dict(mass=sample(rng,heavy,(.1,.5),normal),
               low_mu=sample(rng,usual,low,normal),
               high_mu=sample(rng,usual,(.52,.70),normal),
               spring=sample(rng,usual,(.1,.5),stiff),
               joint=sample(rng,heavy,low,stiff))
    old=np.load(SOURCE)
    first=np.load('eval.npz')
    prev=np.vstack([old['parameters']]+[first[k+'_params'][:,:5] for k in OOD])
    assert not set(map(tuple,prev)) & set(map(tuple,np.vstack(list(specs.values()))[:,:5]))
    store={};rows=[];report=[]
    for dom,params in specs.items():
        tracks=[]
        f=np.column_stack([np.tile(np.arange(1.,5.1,.5),(120,1)),params[:,4]])
        for (a,u,b,v,_,k),fs in zip(params,f):
            tr=np.stack([simulate(a,u,fs,k),simulate(b,v,fs,k)],1)
            assert np.max(abs(tr[:,0,:161]-tr[:,1,:161]))<1e-7
            tracks.append(tr[...,::20])
        pos=np.array(tracks)
        x=np.stack([(np.diff(pos[:,0,0,:9],axis=-1)/20-.6)*3,np.repeat(f[:,[-1]]-3,8,1)],-1)
        p=pos[:,:,:,-1]-pos[:,0:1,0:1,8]
        for key,val in dict(params=params,position=pos,history=x,force=f).items():
            store[dom+'_'+key]=val
        for n,s,y in [('5N',0,None),('farthest',0,None),*get_preds(x,f,old)]:
            if y is None:
                j=np.full(120,8) if n=='5N' else abs(f-f[:,[-1]]).argmax(1)
            else:
                store[f'{dom}_{n}_{s}']=y
                j=abs(y[:,:,0]-y[:,:,1]).argmax(1)
            vals=measure(y,p,j)
            rows.append(dict(domain=dom,method=n,seed=s,**dict(zip(METRICS,vals.mean(0)))))
        print(dom,flush=True)
    for n in METHODS:
        vals=np.array([[r[k] for k in METRICS] for r in rows if r['method']==n])
        report.append(dict(domain='OOD',method=n,seed='all',**dict(zip(METRICS,vals.mean(0)))))
    write('replication.csv',rows+report)
    np.savez_compressed('replication.npz',**store)
if __name__=='__main__':
    main()
