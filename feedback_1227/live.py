from control import *
from monitor import Player,WIN
import subprocess
def paint(d,img):
    frame=np.full((646,960,3),[15,27,43],np.uint8);frame[:576]=img;frame[:48]=[15,27,43]
    text=f"{d.mode.upper()}  |  {no.ALL_NAMES[d.obj]} #{d.ix+1}  {d.conditions[1]}g  |  seed {d.seed}  slot {d.slot} -> P{d.j}   plans {len(d.times)}"
    info=f"Force {d.meter[1]:5.2f} N   Slip {d.meter[0]:5.2f} mm   |   Cyan: thumb   Yellow: fingers   Q close"
    for y,s in [(31,text),(603,Path('status').read_text().strip()[:85] if not video else 'Paired MuJoCo replay    |    Visual only vs visual + contact force and slip'),(630,info)]:
        cv2.putText(frame,s,(13,y),0,.57,(97,242,205),1,cv2.LINE_AA)
    if video:pipe.stdin.write(frame.tobytes());return
    cv2.imshow(WIN,frame[:,:,::-1])
    if cv2.waitKey(9) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
def pair(ix,s):
    for mode in ['visual','feedback']:
        d=Player(TEST[ix%8]);d.seed=s;d.mode=mode;d.ix=ix;d.write=lambda img:paint(d,img)
        try:
            r=control(ix,s,mode,d)
            print(ix,s,mode,r['j'],r['reason'],len(r['ms']),flush=True)
            if video:assert all(r[key]==results[ix,s,mode][key] for key in ['reason','j','max_overlap_mm'])
        finally:d.render.close();d.camera.close()
if __name__=='__main__':
    init_models(False);video='record' in sys.argv
    if not video:
        cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740);cv2.moveWindow(WIN,90,70)
    if video:
        results={(r['ix'],r['train_seed'],r['mode']):r for r in map(json.loads,open('closed_'+SPLIT+'.jsonl'))}
        pipe=subprocess.Popen(('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location='+SPLIT+'.webm').split(),stdin=subprocess.PIPE)
    try:
        k=0
        while True:
            if Path(SPLIT+'_picks.json').exists():
                picks=json.load(open(SPLIT+'_picks.json'))
                if video and k>=len(picks):break
                ix,s=picks[k%len(picks)]
            else:ix,s=[0,6,3,4,23,10,1,13][k%8],SEEDS[k%3]
            pair(ix,s);k+=1
    finally:
        if video:pipe.stdin.close();pipe.wait()
