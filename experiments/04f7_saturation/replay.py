"""Select by simulated truth only, then add all model outputs."""
from study import *
from generate import group as simulate
from pathlib import Path
import json
chosen=[]
for k,name in enumerate(['反转','平台','增长','反转 · 仅轻块触限']):
    for l in (L if k<3 else [None]):
        if k==3:
            i=np.flatnonzero((first[:,7:9,0]>0).all(1)&(first[:,7:9,1]==0).all(1))[0]
            l=level[i]
        else:
            i=np.flatnonzero(main&(level==l)&(tag(delta,.1)==k))[0]
        g=int(group[i]);w=int(i%2)
        _,pos=simulate(g,True)
        trace=pos[1:,w,:,7:9,:].transpose(0,2,1,3)
        x0=trace[0,0,0,-1]-d['y'][g,1,w,7,0]
        time=np.concatenate((np.full((*trace.shape[:-1],1),x0),trace),axis=-1)
        gaps=np.abs(trace[:,:,0,-1]-trace[:,:,1,-1])
        np.testing.assert_allclose(gaps,truth[g,1:,w,7:9],atol=1e-8)
        chosen.append(dict(name=f'{name} · {l} mm · 组 {g+1} {"AB"[w]}',g=g,w=w,
            limit=list(L).index(l),points=time.round(6).tolist(),first=d['first'][g,1:,w,7:9].tolist(),
            params=d['params'][g,2*w:2*w+2].round(4).tolist(),pred={}))
for m in models:
    for case in chosen:case['pred'][m]=[]
    for s in seeds:
        y=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')
        for case in chosen:
            p=gap(y[case['g'],:,case['w'],:,7:9,:])
            case['pred'][m].append(p.round(7).tolist())
Path('replay.html').write_text(Path('template.html').read_text().replace('__DATA__',json.dumps(chosen,ensure_ascii=False,separators=(',',':'))))
print([x['name'] for x in chosen])
