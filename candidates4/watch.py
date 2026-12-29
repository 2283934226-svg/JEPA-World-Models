from pathlib import Path
root=Path(__file__).resolve().parent
exec((root/'run.py').read_text().split('g.lab.init()')[0])
from monitor import reuse
import cv2,subprocess
reuse()
win='OmniHand 3 | Candidate comparison | Q close'
cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1000,672);cv2.moveWindow(win,50,50)
pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=36/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2400000 ! webmmux ! filesink location=../candidates4/comparison.webm'.split(),stdin=subprocess.PIPE)
def draw(img):
 im=np.full((646,960,3),[15,27,43],np.uint8);im[48:576]=img[48:]
 for y,s in [(31,title),(603,f'Force (filtered) {e.meter[1]:.1f} N  |  Wrist-relative drift {e.meter[0]:.2f} mm   |   {expected["reason"]}'),(631,'Cyan: thumb   Yellow: fingers   Red: overlap      |      Simulation replay      |      Q: close')]:
    cv2.putText(im,s,(12,y),0,.57,(97,242,205),1,cv2.LINE_AA)
 if pipe:pipe.stdin.write(im.tobytes())
 cv2.imshow(win,im[:,:,::-1])
 if cv2.waitKey(16) in (27,113) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
try:
 while True:
    for n in (53,5,56,38):
        d=json.loads((root/'validation'/f'{n:03}.json').read_text())
        for a in (0,'swapRoll' if n==56 else 'inward'):
            expected=next(r for r in d['rows'] if r['a']==a)
            c=d['scene'];i=c[0];c[1:3]=map(np.array,c[1:3]);c=tuple(c)
            rollout.scenes=lambda *_:[c]
            e=g.lab.setup(i);e.write=draw;j=expected['pose']
            v=e.trial.gate=Test(e,actions[a]) if a else Branch(e,0)
            orig=rollout.A[j].copy()
            if a=='inward':rollout.A[j,15]-=.003
            title=f"Case {n}  |  {d['obj']}   {c[4]}g   mu {c[5]}   |   "+('BASELINE' if not a else 'NEW: P3, Z -3 mm' if a=='inward' else 'NEW: alternate pose + roll 5 deg')
            r,_=g.episode((i,0,j),None,title)
            rollout.A[j]=orig
            print(title,r['reason'])
            assert r['reason']==expected['reason'] and r['ok']==expected['ok']
    if pipe:pipe.stdin.close();pipe.wait();pipe=None
finally:
 if pipe:pipe.stdin.close();pipe.wait()
 g.lab.env.render.close();g.lab.env.camera.close()
