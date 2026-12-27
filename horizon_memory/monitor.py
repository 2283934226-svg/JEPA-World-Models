from experiment import *
from export_wide import Recorder
import mujoco as mj,cv2,csv
def progress():
    if Path("status").exists():return Path("status").read_text()
    return f"Visual models {len(list(Path().glob('visual_*.pt')))}/3   |   PPO training {sum(len(x.read_text().splitlines()) for x in Path().glob('on_policy_*.jsonl'))}/864   |   train replay"
WIN='OmniHand 3 | MLP vs JEPA | Multi-horizon + memory | Q close'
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
        self.frame_count=getattr(self,"frame_count",0)+1;frame=np.full((646,960,3),[15,27,43],np.uint8);frame[:576]=img
        for y,s in [(31,f'{self.caption}  |  {no.ALL_NAMES[self.obj]}   {g} g   friction {mu:.2f}'),(603,(progress().strip()[:84])),(630,f"Force {self.meter[1]:.2f} N   Slip {self.meter[0]:.2f} mm    Cyan: thumb   Yellow: fingers   Q: close")]:
            cv2.putText(frame,s,(14,y),0,.62,(97,242,205),1,cv2.LINE_AA)
        cv2.imshow(WIN,frame[:,:,::-1])
        if cv2.waitKey(12) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
def reuse():
    import lab
    lab.init()
    e=lab.env
    lab.env=Player(1)
    e.camera.close()
if __name__=='__main__':
    import lab
    reuse()
    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740);cv2.moveWindow(WIN,90,70)
    rows=list(map(json.loads,open('train.jsonl')))
    while True:
        for x in rows:
            d=lab.setup(x['obj'])
            d.caption=f"TRAIN REPLAY | P{x['j']}";d.commands=x['steps'];a=np.array(x['a']);d.view.azimuth=a[10]+125
            r=run_action(d,scenes(x['obj'],x['seed'],9)[x['case']],a,d.caption)
            assert r['reason']==x['reason']
            print(d.caption,r['reason'],flush=True)
