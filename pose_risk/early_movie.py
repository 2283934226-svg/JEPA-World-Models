from rollout import *
from monitor import reuse
import subprocess
reuse()
pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=38/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2000000 ! webmmux ! filesink location=early-risk.webm'.split(),stdin=subprocess.PIPE)
def draw(img):
    im=np.full((646,960,3),[15,27,43],np.uint8);im[48:576]=img[48:]
    for y,s in [(31,title),(603,'Replay | Cyan: thumb    Yellow: other contacts    Red: overlap limit'),(630,f'Force {d.meter[1]:.2f} N   Slip {d.meter[0]:.2f} mm    Early risk: approach + close only')]:
        cv2.putText(im,s,(14,y),0,.62,(97,242,205),1,cv2.LINE_AA)
    pipe.stdin.write(im.tobytes())
try:
    for v in json.load(open('early_replay.json'))[:4]:
        i=v['i'];d=lab.setup(i);d.write=draw
        title=f"{v['method']} P{v['j']} | Early {v['pr']:.1%} | {v['shape']} | {v['seed']} | Outcome: {v['reason']}"
        r=play((i,v['k'],v['j']),title)
        assert r['reason']==v['reason'] and r['peak']==v['peak']
        print(title)
finally:
    pipe.stdin.close();pipe.wait();lab.env.render.close();lab.env.camera.close()
