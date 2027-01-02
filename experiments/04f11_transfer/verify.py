"""Recompute main decisions from unflattened raw files and independently audit the bootstrap."""
from pathlib import Path
import csv,json
import numpy as np
from generate import group,levels
from physics import group as legacy
compare=lambda a,b:np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
samples=json.loads(Path('live/samples.json').read_text())
answers=json.loads(Path('live/answers.json').read_text())
D=np.load('pool.npz')
for c in samples:
    i,j=c['g'],c['j']
    row,p=group(i,True)
    _,old,_,_=legacy((43110,i))
    np.testing.assert_allclose(p[0],old[:,280:].reshape(2,2,10,160)[:,:,7:9],atol=1e-8,rtol=0)
    compare(row[4],D['y'][i]);compare(row[7],D['first'][i])
    check=p[...,:-1]>np.array(levels)[:,None,None,None,None]
    compare(np.where(check.any(-1),check.argmax(-1)+2,0).transpose(0,1,3,2),row[7])
    compare(c['first'],row[7][j])
    compare(np.asarray(c['pos'])[...,1:],p[j].transpose(0,2,1,3).round(8))
    compare(np.asarray(c['pos'])[...,0],np.round(row[-1],8))
print('Six full trajectories, activation times and reference dynamics OK')
scores={(r['zone'],r['model'],r['variant'],r['metric']):r for r in csv.DictReader(open('effects.csv'))}
Y=D['y'][:,1:4];F=D['first'][:,1:4,...,1,0]>0
G=abs(np.diff(Y,axis=-1)[...,0])
H=G.argmax(-1)
z=(H[:,:,0]!=H[:,:,1]) & (F[:,:,0]!=F[:,:,1]) & (np.ptp(G,axis=-1).min(-1)>.1)
idx,lim=np.nonzero(z)
assert (len(idx),len(set(idx)))==(842,818)
assert [(c['g'],c['j']) for c in samples]==[(int(i),int(j)+1) for i,j in zip(idx,lim) if i in idx[lim==j][:2]]
B=[];I=np.arange(len(idx));pos=H[z].argmax(1);hi=F[z].argmax(1)
for m in answers:
    for si,s in enumerate([2701,2702,2703]):
        raw=np.load(f'pred/{m}_{s}.npy')
        pred=abs(np.diff(raw,axis=-1)[...,0])
        truth=np.expand_dims(G,-2)
        regret=np.max(truth,-1)-np.take_along_axis(truth,pred.argmax(-1)[...,None],-1)[...,0]
        tie=np.ptp(pred,axis=-1)<=1e-7
        regret=np.where(tie,.5*np.ptp(truth,axis=-1),regret)
        compare(regret.mean(),float(scores['all',m,'raw','loss'][str(s)]))
        score=np.load(f'pred/out_{m}_{s}.npy')[...,1,0]
        hit=score[z][I,hi]-score[z][I,1-hi]>1e-10
        for ci,c in enumerate(samples):
            i,j=c['g'],c['j']-1
            compare(answers[m][ci][si],np.stack([np.diff(pred[i,j],axis=-1)[...,0].T,score[i,j].T],-1))
        for v in ('raw','true_light','true_heavy','offset'):
            pv=raw[z].copy()
            if v.startswith('true'):
                j=int(v=='true_heavy');pv[...,j]=Y[z][:,:,None,:,j]
            gg=abs(pv[...,0]-pv[...,1])
            if v=='offset':
                ref=np.load(f'pred/ref_{m}_{s}.npy')[z]
                gg-=abs(ref[:,:,0]-ref[:,:,1])[:,None,None,:]
            P=gg[I,pos];Q=gg[I,1-pos]
            R=P[...,1]+Q[...,0]-P[...,0]-Q[...,1]>1e-7
            U=(P[...,1]-P[...,0]>1e-7)&(Q[...,0]-Q[...,1]>1e-7)
            for k,a in [('R',R),('U',U)]:compare(a.mean(),float(scores['main',m,v,k][str(s)]))
            if v=='raw':
                compare(hit.mean(),float(scores['main',m,v,'hit_R'][str(s)]))
                if m=='GRU-JEPA':B.append(hit.astype(float)-R)
        if m!='10NN':
            for extra in (0,1):
                r=np.load(f'pred/axes{extra}_{m}_{s}.npy')
                compare(abs(r[...,0]-r[...,1]),abs(r[...,2]-r[...,3]))
print('All 720 display combinations, per-seed actions, endpoint interventions, reference shifts and axes OK')
n=len(z);den=z.sum(1);num=np.bincount(idx,weights=np.mean(B,axis=(0,2)),minlength=n)
rng=np.random.default_rng(43140)
vals=[]
for _ in range(10000):
    w=rng.multinomial(n,np.full(n,1/n));vals.append(w@num/(w@den))
compare([num.sum()/den.sum(),*np.percentile(vals,[2.5,97.5])],[float(scores['main','GRU-JEPA','raw','gap'][k]) for k in ['mean','lo','hi']])
print('Resampled main interval independently verified')
