from live import *
import subprocess
init_eval(False);C.images=np.load(SPLIT+'.npy')
rows=list(map(json.loads,open('closed_'+SPLIT+'.jsonl')))
picks=[]
if SPLIT=='old':
    for seed,mode,success in zip(SEEDS,['blank','shuffle','remap'],[True,False,True]):
        for a in rows:
            if a['train_seed']!=seed or a['mode']!=mode or a['passed']!=success:continue
            b=next(r for r in rows if r['train_seed']==seed and r['ix']==a['ix'] and r['mode']=='normal')
            if a['passed']!=b['passed'] and a['j']!=b['j']:
                picks.extend([b,a]);break
else:
    for i,ok in [(0,True),(1,False),(6,True),(7,False)]:
        picks.append(next(r for r in rows if r['ix']%8==i and r['passed']==ok))
def video(img):
    frame=np.full((646,960,3),[15,27,43],np.uint8);frame[:576]=img;frame[:48]=[15,27,43]
    label=f"{SPLIT.upper()} #{a['ix']+1}   {a['mode']}  |  seed {a['train_seed']}   {a['shape']}   {a['mass']}g  mu {a['mu']}   |   P{d.j}"
    for y,s in [(31,label),(603,f"Fast-JEPA  |  {len(d.times)} decisions   |   replay {idx+1}/{len(picks)}"),(630,'Cyan: thumb   Yellow: fingers   Red: overlap limit')]:
        cv2.putText(frame,s,(14,y),0,.59,(97,242,205),1,cv2.LINE_AA)
    pipe.stdin.write(frame.tobytes())
pipe=subprocess.Popen(('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location='+SPLIT+'.webm').split(),stdin=subprocess.PIPE)
try:
    for idx,a in enumerate(picks):
        d=Player(a['obj']);d.write=video
        try:
            r=control(a['ix'],a['train_seed'],a['mode'],d)
            assert all(r[k]==a[k] for k in ['reason','j','max_overlap_mm'])
            print(a['ix'],a['mode'],a['shape'],a['reason'])
        finally:d.render.close();d.camera.close()
finally:pipe.stdin.close();pipe.wait()
assert pipe.returncode==0
