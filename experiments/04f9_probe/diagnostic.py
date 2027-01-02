"""Post hoc. Distinguish pair ranking, pair classification and physical effects."""
from score import *
rows=[];sample=[]
for m in names:
    for s in seeds:
        a,v=outputs(m,s)
        cls=a>=0
        ok=cls==hit[:,None]
        pair_ok=(ok[::2]&ok[1::2]).mean(1)
        native=outputs(m+'_native',s)[1] if m in models else None
        d=gapchange(v)
        for name,z in [('single',main),('late',late),('resting',still)]:
            good=ok[z].all(-1)
            row=dict(method=m,seed=s,zone=name,count=z.sum(),
                     twins_both_correct=pair_ok[matched].mean(),both_contacts=good.mean(),
                     correct_direction_when_both=(d[z][good]<-.1).mean() if good.any() else np.nan)
            if native is not None:
                u=gapchange(native[z])
                row.update(native_recall=(u<-.1).mean(),
                        native_recall_given_both=(u[good]<-.1).mean() if good.any() else np.nan,
                        joint_miss=(good&(u>=-.1)).mean(),
                        native_mae_given_both=np.abs(u-td[z,None])[good].mean() if good.any() else np.nan)
            rows.append(row)
        if native is not None:
            u=gapchange(native)
            for q in ix[main]:
                sample.append(dict(model=m,seed=s,group=grp[q]+n+1,world='AB'[q%2],limit=lim[q],
                    first45=first[q,0,0],first5=first[q,1,0],near_rest=int(still[q]),
                    true_delta=td[q],predicted_delta=u[q].mean(),probe_delta=d[q].mean(),
                    both_contacts=ok[q].all(-1).mean(),native_recall=(u[q]<-.1).mean(),
                    joint_miss=(ok[q].all(-1)&(u[q]>=-.1)).mean()))
# Extend dictionaries to a common schema.
for r in rows:
    for k in ['native_recall','native_recall_given_both','joint_miss','native_mae_given_both']:
        if k not in r:r[k]=np.nan
avg=[]
for m in names:
    for z in ['single','late','resting']:
        rr=[r for r in rows if r['method']==m and r['zone']==z]
        v={k:np.mean([r[k] for r in rr]) for k in list(rr[0])[4:]}
        if m in models:
            v['native_recall_given_both']=1-v['joint_miss']/v['both_contacts']
            v['native_mae_given_both']=np.average([r['native_mae_given_both'] for r in rr],weights=[r['both_contacts'] for r in rr])
        avg.append(dict(method=m,seed='avg',zone=z,count=rr[0]['count'],**v))
for r in rows+avg:
    for k in list(r):
        if isinstance(r[k],float) and np.isnan(r[k]):r[k]=''
save('diagnostics',rows+avg);save('single_cases',sample)
