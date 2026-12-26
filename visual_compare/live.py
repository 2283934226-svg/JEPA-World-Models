from evaluate import *
from monitor import Player,WIN
import subprocess
def draw_screen(e,img):
    global closed
    _,g,mu=e.conditions
    f=np.full((646,960,3),[15,27,43],np.uint8);f[:576]=img;f[:48]=[15,27,43]
    cap=f"{e.name}  |  {no.ALL_NAMES[e.obj]} #{e.k+1}   {g}g  mu {mu:.2f}   |  grasp {e.j}   plans {len(e.times)}"
    for y,s in [(31,cap),(602,Path('status').read_text().strip()[:86]),(630,'LIVE control   /   Cyan: thumb   Yellow: fingers   Red: overlap limit   /   Q: close')]:
        cv2.putText(f,s,(13,y),0,.59,(97,242,205),1,cv2.LINE_AA)
    if recording:pipe.stdin.write(f.tobytes())
    if not closed:
        cv2.imshow(WIN,f[:,:,::-1])
        if cv2.waitKey(10) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:
            closed=True;cv2.destroyAllWindows()
            if not recording:raise SystemExit
@t.inference_mode()
def live(i,k,name):
    d=Player(i)
    try:
        t.manual_seed(230000+10*i+k)
        d.name=name;d.k=k;d.times=[]
        d.write=lambda img:draw_screen(d,img)
        c=scenes(i,SEED,9)[k]
        d.window=None;d.prepare(c);d.window=d
        img=cv2.resize(d.camera.last_rgb,(64,48),interpolation=cv2.INTER_AREA)
        target=goal(img);actions=t.zeros(3,6)
        def replan(phase):
            if phase and name not in ('Fast-JEPA','No-CEM'):return
            current=frame(d) if phase else img
            tic=time.perf_counter()
            actions[phase:]=decide(name,current,target,phase,actions[phase-1],i)
            d.times.append(time.perf_counter()-tic);d.commands=actions[1:,4:].tolist()
        d.replan=replan;replan(0)
        d.j=int(actions[0,:4].argmax());a=menu(i)[d.j]
        d.view.azimuth=a[10]+125
        old=wrist.library;wrist.library=lambda:np.array([a])
        try:r=d.run7(c,0,name,prepared=True)
        finally:wrist.library=old
        print(i,k,name,r['reason'],len(d.times),flush=True)
        return r
    finally:d.render.close();d.camera.close()
if __name__=='__main__':
    recording=False;closed=False
    warm(False);cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740)
    k=0;captured=False
    while not closed:
        if Path('done').exists():
            picks=list(map(json.loads,open('highlights.jsonl')))
            if not captured:
                pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=viewer-recording.webm'.split(),stdin=subprocess.PIPE)
                recording=True
                try:
                    for a in picks:
                        r=live(a['obj'],a['case'],a['method'])
                        assert r['reason']==a['reason'],(r['reason'],a['reason'])
                finally:pipe.stdin.close();pipe.wait()
                recording=False;captured=True
                print('video ready',flush=True)
            else:
                a=picks[k%len(picks)];live(a['obj'],a['case'],a['method']);k+=1
        else:
            live(TEST[k%8],(k//8)%9,'Fast-JEPA');k+=1
