"""Display first matching examples in simulator order with frozen endpoints."""
from analysis8 import *
from generate import group as simulate
import json
chosen=[]
for name,z in [('单侧',main),('双侧平台',both&flat),('新触限',new)]:
    for l in [128,152,180]:
        valid=i[z&(level==l)]
        if not len(valid):continue
        q=valid[0];g=int(group[q]);w=int(q%2)
        _,pos=simulate(g,True)
        trace=pos[1:,w,:,7:9,:].transpose(0,2,1,3)
        x0=d['origin'][g]
        time=np.concatenate((np.full((*trace.shape[:-1],1),x0),trace),axis=-1)
        np.testing.assert_allclose(trace[..., -1]-x0,d['y'][g,1:,w,7:9],atol=1e-8)
        chosen.append(dict(name=f'{name} · {l} mm · {g+1}{"AB"[w]}',g=g,w=w,
            limit=[128,152,180].index(l),points=time.round(7).tolist(),first=d['first'][g,1:,w,7:9].tolist(),
            params=d['params'][g,2*w:2*w+2].round(4).tolist(),pred={}))
for m in models:
    for c in chosen:c['pred'][m]=[]
    for s in seeds:
        model=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')
        for c in chosen:
            p=model[c['g'],:,c['w'],:,7:9,:]+d['origin'][c['g']]
            c['pred'][m].append(p.round(7).tolist())
Path('replay.html').write_text(Path('template.html').read_text().replace('__DATA__',json.dumps(chosen,ensure_ascii=False,separators=(',',':'))))
print([x['name'] for x in chosen])
