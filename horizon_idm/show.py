from guard import *
from monitor import reuse
import sys,subprocess
WIN='OmniHand 3 | 80 / 320 / 640 ms + IDM | Q close'
video='record' in sys.argv
def draw(img):
    g=d.guard
    nxt=f"{g.pred:.2f}mm" if g.predict and getattr(g,"phase","") in ("Lift","Carry") else "off"
    im=np.full((646,960,3),[15,27,43],np.uint8);im[48:576]=img[48:]
    msg='Cyan thumb / yellow fingers / red overlap | Q close' if video else Path('status').read_text().strip()
    if getattr(g,'phase','') in ('Lift','Carry') and getattr(g.predict,'log',None):
        targets=g.predict.log[-1]
        msg='Goal | relative movement mm | '+'   '.join(f'{h}ms: {np.linalg.norm(q[:3]):.2f}' for h,q in zip([80,320,640],targets) if q is not None)
    for y,s in [(31,title),(603,msg),(630,f'Force {d.meter[1]:.1f}N  Drift {d.meter[0]:.2f}mm  Thumb {g.u[0]:+.3f} Fingers {g.u[1]:+.3f} Wrist {g.u[2]:+.3f}/{g.u[3]:+.3f} Nm')]:
        cv2.putText(im,s,(12,y),0,.56,(97,242,205),1,cv2.LINE_AA)
    if video:pipe.stdin.write(im.tobytes());return
    cv2.imshow(WIN,im[:,:,::-1])
    if cv2.waitKey(8) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
if __name__=='__main__':
    if group=='test':
        from assess import load
        nets=load()
    reuse()
    if video:pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=36/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2400000 ! webmmux ! filesink location=goals.webm'.split(),stdin=subprocess.PIPE)
    else:cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740);cv2.moveWindow(WIN,60,65)
    n=0
    try:
        while True:
            if group=='train':
                rows=[(z,json.loads(l)) for z,l in enumerate(open('selection.jsonl')) if l.endswith('\n') and json.loads(l)[4]]
                z,(i,k,j,gain,_,_)=rows[n%len(rows)];name='DEMO replay';rng=explore(78001+z);pred=lambda s:rng(s)*gain
            else:
                picks=json.load(open('replay.json'))
                if video and n>=len(picks):break
                v=picks[n%len(picks)];i,k,j=v['i'],v['k'],v['j'];name=v['name'];pred=nets.get(name)
            title=f'{name} | {no.ALL_NAMES[i]} P{j} | {[55,95,125][k%3]}g | friction {[.5,.85,1.1][k//3]}'
            if video:title+=" | "+v["reason"]
            d=lab.setup(i);d.write=draw
            r,_=episode((i,k,j),pred,title)
            print(title,r['reason'],r['slip'])
            if group=='test' and 'reason' in v:assert all(r[key]==v[key] for key in ['reason','slip','peak'])
            n+=1
    finally:
        if video:pipe.stdin.close();pipe.wait()
        lab.env.render.close();lab.env.camera.close()
