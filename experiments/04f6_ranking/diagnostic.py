"""Exploratory attribution after inspecting 4F-6 examples, with no model changes."""
from ranking import *
rows=[]
for i,m in enumerate(models):
    for j,s in enumerate(seeds):
        ch=old['choice'][i,j].reshape(N,8)
        loss=old['loss'][i,j].reshape(N,8)
        active=hit[ids[:,None],ch]
        third=(ch!=u[:,None])&(ch!=v[:,None])
        high=ch==8
        for zone in ['all','boundary','active','near','far']:
            w=weights['CR']*masks[zone];w=w/w.sum()
            for kind,flag in [('third_or_lower',third),('third_active',third&active),('third_5N',third&high),('third_active_5N',third&active&high),('wrong',ch!=u[:,None])]:
                prob=w@flag.mean(1);cost=w@(flag*loss).mean(1)
                rows.append(dict(model=m,seed=s,zone=zone,kind=kind,prob=prob,cost=cost,loss=w@loss.mean(1)))
out=[]
for m in models:
    for zone in ('all','boundary','active','near','far'):
        for kind in dict.fromkeys(r['kind'] for r in rows):
            sel=[r for r in rows if r['model']==m and r['zone']==zone and r['kind']==kind]
            avg={k:np.mean([r[k] for r in sel]) for k in ['cost','prob','loss']}
            out.append(dict(model=m,zone=zone,kind=kind,**avg,fraction=avg['cost']/avg['loss'],conditional=avg['cost']/avg['prob'] if avg['prob'] else ''))
save('posthoc',out);save('posthoc_seeds',rows)
