import sys
from control import *
from monitor import Player,WIN,reuse
import subprocess
def paint(d,img):
    frame=np.full((646,960,3),[15,27,43],np.uint8);frame[:576]=img;frame[:48]=[15,27,43]
    text=f"{d.mode.upper()}  |  {no.ALL_NAMES[d.obj]} #{d.ix+1}  {d.conditions[1]}g  |  seed {d.seed}  P{d.j}  80 ms forecast"
    sv=d.servo.early
    wrist=sv.cur[:3]*2
    post=sv.cur[3:]*[.05,.045]*57.29578
    pred=sv.pred if sv.pred is not None else [0,0]
    info=f"dXY {pred[0]:+.1f},{pred[1]:+.1f}mm  Wrist {wrist[0]:+.1f},{wrist[1]:+.1f},{wrist[2]:+.1f}mm  Thumb/fingers {post[0]:+.1f}/{post[1]:+.1f}deg  {d.meter[1]:.1f}N"
    for y,s in [(31,text),(603,Path('status').read_text().strip()[:85] if not video else 'Approach + close slow-mo | Cyan: thumb  Yellow: fingers  Red: overlap'),(630,info)]:
        cv2.putText(frame,s,(13,y),0,.57,(97,242,205),1,cv2.LINE_AA)
    if video:pipe.stdin.write(frame.tobytes());return
    cv2.imshow(WIN,frame[:,:,::-1])
    if cv2.waitKey(9) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
def pair(ix,s,modes):
    for mode in modes:
        d=lab.setup(TEST[ix%8]);d.seed=s;d.mode=mode;d.ix=ix;d.write=lambda img:paint(d,img)
        try:
            r=control(ix,s,mode,d)
            print(ix,s,mode,r['j'],r['reason'],len(r['trace']),flush=True)
            if video:assert all(r[key]==results[ix,s,mode][key] for key in ['reason','j','max_overlap_mm','first'])
        finally:d.window=None
if __name__=='__main__':
    init_models(False);reuse();video='record' in sys.argv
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
                ix,s,modes=picks[k%len(picks)]
            else:ix,s=[29,58,33,39,69,26,57,63][k%8],SEEDS[k%3]
            if not Path(SPLIT+'_picks.json').exists():
                modes=[['mlp','jepa'],['mlp_full','jepa_full'],['mlp','jepa'],['mlp_full','jepa_full']][k%4]
            pair(ix,s,modes);k+=1
    finally:
        lab.env.render.close();lab.env.camera.close()
        if video:pipe.stdin.close();pipe.wait()
