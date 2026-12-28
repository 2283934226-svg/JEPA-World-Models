from guard import *
from monitor import reuse
import sys,subprocess
WIN='OmniHand 3 | Phase test + IDM | Q close'
video='record' in sys.argv
def draw(img):
    g=d.guard
    nxt=f"{g.pred:.2f}mm" if g.predict and getattr(g,"phase","") in ("Lift","Carry") else "off"
    im=np.full((646,960,3),[15,27,43],np.uint8);im[48:576]=img[48:]
    msg='Cyan thumb / yellow fingers / red overlap | Q close' if video else Path('status').read_text().strip()
    ph=d.physics
    if ph.n:msg=f'{ph.mode} | Force EMA {ph.f:.1f} N   Peak {ph.peak:.1f} N   >12N: {ph.over} ms   Max air slip {ph.slip:.2f} mm'
    for y,s in [(31,title),(603,msg),(630,f'Cyan thumb / Yellow fingers / Red overlap   |   {ph.braked} ms brake  | Q close')]:
        cv2.putText(im,s,(12,y),0,.56,(97,242,205),1,cv2.LINE_AA)
    if video:pipe.stdin.write(im.tobytes());return
    cv2.imshow(WIN,im[:,:,::-1])
    try:
        if cv2.waitKey(8) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
    except cv2.error:raise SystemExit
if __name__=='__main__':
    if group=='test':
        from assess import load
        nets=load()
    reuse()
    if video:pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=36/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2400000 ! webmmux ! filesink location=phases.webm'.split(),stdin=subprocess.PIPE)
    else:cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740);cv2.moveWindow(WIN,60,65)
    n=0
    try:
        while True:
            if group=='train':
                rows=[(z,json.loads(l)) for z,l in enumerate(open('selection.jsonl')) if l.endswith('\n') and json.loads(l)[4]]
                z,(i,k,j,gain,_,_)=rows[n%len(rows)];name='DEMO replay';rng=explore(78001+z);pred=lambda s:rng(s)*gain
            else:
                picks=json.load(open('video.json' if video else 'replay.json'))
                if video and n>=len(picks):break
                v=picks[n%len(picks)];i,k,j=v['i'],v['k'],v['j'];name=v['name'];pred=nets[name];pred.active=v.get("safe",False)
            title=['BASE ','LIMIT ','BRAKE ','ADAPT ','HYBRID ','LIFT ','LATE '][int(pred.active)]+f'{name[6:]} | {no.ALL_NAMES[i]} P{j} | {[55,95,125][k%3]}g | friction {[.5,.85,1.1][k//3]}'
            if video:title+=" | "+v["reason"]
            d=lab.setup(i);d.write=draw
            r,_=episode((i,k,j),pred,title)
            print(title,r['reason'],r['slip'])
            if group=='test' and 'reason' in v:assert all(r[key]==v[key] for key in ['reason','slip','peak','peakN','over_ms','changed_ms','brake_ms'])
            n+=1
    finally:
        if video:pipe.stdin.close();pipe.wait()
        lab.env.render.close();lab.env.camera.close()
