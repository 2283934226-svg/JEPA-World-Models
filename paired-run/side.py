from watch import *
import pure,subprocess
from analyze import rows
def render(pair):
    suite,case=pair
    i=case-1
    t=Small() if suite=='ppo' else Movie()
    clips=[]
    for mode in ['base','new']:
        frames=[]
        def write(img):
            frames.append(img.copy())
        t.write=write
        if suite=='ppo' and mode=='new':
            expected=rows('pure_test')[i]
            r=pure.run((tests[i],expected['plan'],i),t,'JEPA')
            title='Fast-JEPA | independent'
        else:
            typ='base' if mode=='base' else 'JEPA'
            expected=next(x for x in rows(suite) if x['mode']==typ and x['index']==case)
            r=show(t,suite,i,typ)
            title=('PPO' if suite=='ppo' else 'Optimized')+(' baseline' if mode=='base' else ' + Fast-JEPA')
        assert r['reason']==expected['reason'],(suite,case,r,expected)
        clips.append((frames,title))
    t.render.close();t.camera.close()
    cmd='gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=1440 height=432 framerate=21/1 ! videoconvert ! vp8enc deadline=1 threads=2 target-bitrate=3900000 ! webmmux ! filesink'.split()
    path=f'clip-{case}.webm'
    proc=subprocess.Popen(cmd+['location='+path],stdin=subprocess.PIPE)
    for n in range(max(len(f) for f,_ in clips)):
        parts=[]
        for f,title in clips:
            pic=f[min(n,len(f)-1)].copy();pic[:48]=[18,25,33]
            cv2.putText(pic,f"{title}  |  #{case}  {r['shape']}",(12,33),cv2.FONT_HERSHEY_SIMPLEX,.78,(85,244,210),2,cv2.LINE_AA)
            parts.append(pic)
        proc.stdin.write(cv2.resize(np.hstack(parts),(1440,432),interpolation=cv2.INTER_AREA).tobytes())
    proc.stdin.close();assert proc.wait()==0
    print('配对视频已核验',case,flush=True)
    return path
if __name__=='__main__':
    setup()

    paths=list(map(render,[('ppo',2),('ppo',5),('ppo',37),('ppo',32),('heavy',94),('heavy',96),('heavy',28),('heavy',103)]))
    import compare
    compare.small.camera.close();compare.large.camera.close()
    cmd=['gst-launch-1.0','-q','concat','name=c','!','webmmux','!','filesink','location=paired.webm']
    for f in paths:cmd+=['filesrc','location='+f,'!','matroskademux','!','queue','!','c.']
    subprocess.run(cmd,check=True)
