from control import *
from monitor import reuse
import subprocess,csv
def play(ix,seed,mode,start,hit,end):
    key=f"{ix}_{seed}_{mode}"
    records=list(csv.DictReader(open('touch/'+key+'.csv')))
    e=lab.setup(TEST[ix%8]);e.mode=mode
    def capture(t):
        ms=round(1000*t)
        e.frames=1
        return start<=ms<=end and (abs(ms-hit)<20 or ms%5==0)
    e.trial.capture=capture
    def paint(img):
        ms=round(e.trial.data.time*1000)
        if not start<=ms<=end:return
        r=records[ms-1];f=float(r['hand_N'])
        out=np.full((662,960,3),[15,27,43],np.uint8);out[:576]=img;out[:48]=[15,27,43]
        title=f"{no.ALL_NAMES[e.obj]} #{ix+1}  {mode.upper()}  |  {ms} ms    First hand force: {hit} ms"
        detail=f"Hand force {f:.3f} N    |    {'BEFORE CONTACT' if ms<hit else r['link'].upper() if f>0 else 'NO HAND FORCE'}    |    Speed {float(r['speed_mm_s']):.1f} mm/s"
        dist=f"XY shift {float(r['xy_mm']):.2f} mm    |    Same time, hand parked: {float(r['parked_xy_mm']):.2f} mm"
        for y,s in [(31,title),(606,detail),(640,dist)]:
            cv2.putText(out,s,(12,y),0,.64,(255,206,79) if f>0 else (97,242,205),1,cv2.LINE_AA)
        for _ in range(3 if abs(ms-hit)<=5 else 1):pipe.stdin.write(out.tobytes())
    e.write=paint
    r=control(ix,seed,mode,e)
    assert min(x for x in r['first'] if x!=None)+740==hit
    print(key,hit,r['reason']);e.window=None
if __name__=='__main__':
    assert SPLIT=='new'
    init_models(False);reuse()
    pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=662 framerate=20/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2400000 ! webmmux ! filesink location=contact_audit.webm'.split(),stdin=subprocess.PIPE)
    try:
        play(13,2701,'mlp_both',280,575,690)
        play(26,2701,'jepa_both',1100,1233,1340)
    finally:
        lab.env.render.close();lab.env.camera.close();pipe.stdin.close();assert pipe.wait()==0
