from gate import *
from monitor import reuse
import sys,subprocess
WIN='OmniHand 3 | Lift readiness + IDM | Q close'
video='record' in sys.argv
def draw(img):
    g=d.guard
    nxt=f"{g.pred:.2f}mm" if g.predict and getattr(g,"phase","") in ("Lift","Carry") else "off"
    im=np.full((646,960,3),[15,27,43],np.uint8);im[48:576]=img[48:]
    msg='Cyan thumb / yellow fingers / red overlap | Q close' if video else Path('status').read_text().strip()
    gate=d.trial.gate
    if gate.steps:
        prob=gate.score[-1] if gate.score else None
        info=f"Lift now {prob[0][0]:.0%} | chosen {prob[gate.action-int(len(gate.score)>1)][0]:.0%}" if prob else 'Fixed delay'
        state='LIFT' if gate.started else 'WAIT'
        msg=f"{state} +{gate.delay} ms  |  {info} | "+['normal','normal','normal','ring + pinky','index + middle'][gate.action]
    for y,s in [(31,title),(603,msg),(630,f'Force {d.meter[1]:.1f} N | Drift {d.meter[0]:.2f} mm | Cyan thumb / yellow fingers / red overlap | Q close')]:
        cv2.putText(im,s,(12,y),0,.56,(97,242,205),1,cv2.LINE_AA)
    if video:pipe.stdin.write(im.tobytes());return
    cv2.imshow(WIN,im[:,:,::-1])
    try:
        if cv2.waitKey(8) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
    except cv2.error:raise SystemExit
if __name__=='__main__':
    assess.nets=load()
    if group=='test':
        from decision import load_gates
        gates=load_gates()
    reuse()
    if video:pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=36/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2400000 ! webmmux ! filesink location=lift.webm'.split(),stdin=subprocess.PIPE)
    else:cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740);cv2.moveWindow(WIN,60,65)
    n=0
    try:
        while True:
            if group=='train':
                rows=[json.loads(l) for l in open('train.jsonl') if l.endswith('\n')]
                v=rows[(n*17)%len(rows)]
                rule=v['action'];tag='COLLECT'
            else:
                picks=json.load(open('video.json' if video else 'replay.json'))
                if video and n>=len(picks):break
                v=picks[n%len(picks)];tag=v['mode'];rule=gates[v['name']] if tag=='learned' else v['action']
            i,k,j,name=v['i'],v['k'],v['j'],v['name']
            title=f'{tag} {name[6:]} | {no.ALL_NAMES[i]} P{j} | {[55,95,125][k%3]}g | friction {[.5,.85,1.1][k//3]}'
            if video:title+=" | "+v["reason"]
            d=lab.setup(i);d.write=draw
            r=execute((i,k,j),name,rule,title)
            print(title,r['reason'],r['delay'])
            assert all(r[key]==v[key] for key in ['reason','peak','delay','action'])
            n+=1
    finally:
        if video:pipe.stdin.close();pipe.wait()
        lab.env.render.close();lab.env.camera.close()
