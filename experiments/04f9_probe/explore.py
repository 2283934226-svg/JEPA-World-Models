"""First eligible rows in simulation order. Include all seeds and measurements."""
from score import *
import json
chosen=[]
for title,mask in [('异结果孪生对',None),('单侧触限',main),('两档近静止',still)]:
    ids=[(int(a)*2,int(f)) for a,f in np.argwhere(matched)[:12]] if mask is None else [(int(q),1) for q in ix[mask][:6]]
    for q,f in ids:
        j=q//2*2
        chosen.append(dict(name=f'{title} · {grp[q]+n+1} · {lim[q]} mm · {4.5+f*.5:g} N',
            idx=j,f=f,w=q-j,truth=hit[j:j+2].astype(int).tolist(),times=first[j:j+2,:,0].tolist(),
            actual=T[j:j+2].round(7).tolist(),pred={}))
for m in ['GRU-JEPA','GRU','MLP-JEPA','MLP','raw','GRU_random','MLP_random','history']:
    for c in chosen:c['pred'][m]=[]
    for s in seeds:
        a,v=outputs(m,s);u=outputs(m+'_native',s)[1] if m in models else None
        for c in chosen:
            j=c['idx'];z=slice(j,j+2)
            c['pred'][m].append([a[z].round(8).tolist(),v[z].round(7).tolist(),None if u is None else u[z].round(7).tolist()])
Path('explore.html').write_text(Path('template.html').read_text().replace('__DATA__',json.dumps(chosen,separators=(',',':'),ensure_ascii=False)))
