import sys
from control import *
from monitor import Player,WIN,reuse
import subprocess
def paint(d,img):
    frame=np.full((646,960,3),[15,27,43],np.uint8);frame[:576]=img;frame[:48]=[15,27,43]
    _,mem,multi=flags(d.mode)
    sv=d.servo.early
    span='80/160/320/640' if multi else '80'
    text=f"{d.mode.upper()} | {no.ALL_NAMES[d.obj]} #{d.ix%144+1} {d.conditions[1]}g | {d.seed} P{d.j} | {span}ms | hist {max(0,len(sv.info)-1) if mem else 0}"
    v=sv.policy.pred[-1] if sv.policy.pred else []
    ds=' '.join(f'{np.linalg.norm(a):.1f}' for a in v)
    info=f"Pred motion mm [{ds}]  Force {d.meter[1]:.2f} N  Slip {d.meter[0]:.1f} mm  Wrist {np.linalg.norm(sv.cur[:3])*2:.1f} mm"
    for y,s in [(31,text),(603,(Path("status").read_text().strip()[:85] if Path("status").exists() else "Replay | Cyan thumb, Yellow fingers, Red overlap | Q close") if not video else 'Approach + close slow-mo | Cyan: thumb  Yellow: fingers  Red: overlap'),(630,info)]:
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
        pipe=subprocess.Popen(('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=32/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location='+SPLIT+'.webm').split(),stdin=subprocess.PIPE)
    try:
        k=0
        while True:
            if Path(SPLIT+'_picks.json').exists():
                picks=json.load(open(SPLIT+'_picks.json'))
                if video and k>=len(picks):break
                ix,s,modes=picks[k%len(picks)]
            else:ix,s=[145,146,149,151,153,154,157,159][k%8],SEEDS[k%3]
            if not Path(SPLIT+'_picks.json').exists():
                modes=[MODES,MODES,MODES,MODES][k%4]
            pair(ix,s,modes);k+=1
    finally:
        lab.env.render.close();lab.env.camera.close()
        if video:pipe.stdin.close();pipe.wait()
