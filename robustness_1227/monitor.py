from experiment import *
from export_wide import Recorder
import mujoco as mj,cv2,csv
def progress():
    if Path("status").exists():return Path("status").read_text()
    return f"Visual models {len(list(Path().glob('visual_*.pt')))}/3   |   PPO training {sum(len(x.read_text().splitlines()) for x in Path().glob('on_policy_*.jsonl'))}/864   |   train replay"
WIN='OmniHand 3 | Robustness 1227 | Q close'
class Player(MultiWrist, Recorder):
    def __init__(self,obj):
        MultiWrist.__init__(self,obj)
        self.window=self;self.gains=[1.,1.,12.];self.v=np.zeros(18);self.shift=np.zeros(3)
        self.render=mj.Renderer(self.trial.model,height=480,width=640)
        self.view=mj.MjvCamera();self.view.lookat[:]=[0,.045,.095]
        self.view.distance=.56;self.view.elevation=-24;self.frames=0
    def write(self,img):
        _,g,mu=self.conditions
        img[:48]=[15,27,43]
        frame=np.full((646,960,3),[15,27,43],np.uint8);frame[:576]=img
        for y,s in [(31,f'{self.caption}  |  {no.ALL_NAMES[self.obj]}   {g} g   friction {mu:.2f}'),(603,(progress().strip()[:84])),(630,'Cyan: thumb   Yellow: fingers   Red: penetration limit    Q: close')]:
            cv2.putText(frame,s,(14,y),0,.62,(97,242,205),1,cv2.LINE_AA)
        cv2.imshow(WIN,frame[:,:,::-1])
        if cv2.waitKey(12) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
import time
def show(i,c,a,caption,steps=None):
    d=Player(i)
    try:
        d.caption=caption;d.view.azimuth=a[10]+125
        if steps is not None:d.commands=steps
        r=run_action(d,c,a,caption)
        print(caption,r['reason'],flush=True)
        return r
    finally:d.render.close();d.camera.close()
if __name__=='__main__':
    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740)
    k=0
    while True:
        if Path('feed.jsonl').exists():
            lines=Path('highlights.jsonl' if Path('done').exists() else 'feed.jsonl').read_text().splitlines()
            if lines:
                x=json.loads(lines[-1-k%min(len(lines),6)] if not Path("done").exists() else lines[k%len(lines)])
                i=x['obj'];show(i,scenes(i,x['seed'],9)[x['case']],np.array(x['a']),x['caption'],x.get('steps'));k+=1;continue
        i=[35,37,39,40,33,34][k%6]
        show(i,scenes(i,128000,9)[k%9],candidates(int(lib.nearest(no.geom_feature(i))[0]))[0],'Baseline replay | NN')
        k+=1
