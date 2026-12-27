import live as L,control as C
from control import *
assert SPLIT=='new'
C.init_models(False);L.reuse();L.video=True
rows=list(map(json.loads,open('probe.jsonl')))
assert len(rows)==216
L.pipe=L.subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=probe.webm'.split(),stdin=L.subprocess.PIPE)
try:
    for j in (8,12):
        L.results={(r['ix'],r['train_seed'],r['mode']):r for r in rows if r['j']==j}
        def priority(r):
            other=L.results[r['ix'],r['train_seed'],'mlp']
            return (r['passed'],r['passed']!=other['passed'],other['passed'],len(r['trace']))
        r=max((x for x in L.results.values() if x['mode']=='jepa'),key=priority)
        i,s=r['ix'],r['train_seed']
        C.plans[i,s]=dict(obj=TEST[5],j=j,a=expand.menu(TEST[5])[j],seed=271001,case=i//8,plans=[[[0.,0.],[0.,0.]]])
        L.pair(i,s,['mlp','jepa'])
finally:
    lab.env.render.close();lab.env.camera.close();L.pipe.stdin.close();assert L.pipe.wait()==0
