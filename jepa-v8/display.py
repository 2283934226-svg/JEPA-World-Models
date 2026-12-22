from search8 import *
from export_wide import Recorder
win='OmniHand 3 | V8 force and slip | Q to close'
def tail(name):
    f=Path(name)
    if f.exists():
        lines=f.read_text().splitlines()
        if lines:return lines[-1]
    return ''
class Display(Wrist,Recorder):
    def __init__(self,d):
        Wrist.__init__(self,d)
        self.window=self
        self.render=mj.Renderer(self.trial.model,height=480,width=640)
        self.view=mj.MjvCamera();self.view.lookat[:]=[0,.045,.095]
        self.view.distance=.65;self.view.elevation=-19;self.frames=0
    def write(self,img):
        p=self.p;q=self.trial.data.qpos
        d,g,mu=self.conditions
        frame=np.full((672,960,3),[15,27,43],np.uint8);frame[:576]=img;frame[:48]=[15,27,43]
        slip,force,corr,wr,wp=self.meter
        obj={1:'1 chopstick',2:'2 chopsticks'}.get(d,f'Cylinder {d} mm')
        for y,txt in [(31,f'{self.caption}  |  {obj}   {g} g each   friction {mu:.2f}'),(599,f'Slip from lift {slip:.2f} mm  |  Normal force {force:.2f} N  |  Grip correction {math.degrees(corr):+.2f} deg'),(628,f'Roll {p[12]+math.degrees(q[self.adr]):+.1f}   Pitch {math.degrees(q[self.pitch]):+.1f}   |  Feedback roll {wr:+.2f}   pitch {wp:+.2f} deg'),(655,tail('training.log')[:88]+'   |   Q closes viewer')]:
            cv2.putText(frame,txt,(12,y),0,.59 if y==31 else .53,(97,242,205) if y!=599 else (255,225,160),1,cv2.LINE_AA)
        if hasattr(self,'sink'):self.sink.write(frame.tobytes());return
        cv2.imshow(win,frame[:,:,::-1])
        if cv2.waitKey(21) in [27,113] or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
    def close(self):
        self.camera.close();self.render.close()
    def play(self,k,d,case=None,opt=None):
        best=json.loads(Path('policy.json').read_text()) if Path('policy.json').exists() else {}
        j,g,x=opt or best.get(str(d),[6 if d>2 else 0,[1.,1.,12.],zero])
        self.gains=g;self.shift=np.array(x)
        self.caption=('V8 LIVE' if str(d) in best else 'PROBE')+f' #{k+1}   P{j}'
        self.view.azimuth=(library()[j,10] if d>2 else 270)+125
        case=case or scenes(d,89601+k,9)[k%9]
        r=self.run7(case,j,self.caption)
        print(self.caption,d,r['reason']);return r
if __name__=='__main__':
    cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1440,1008)
    k=0
    while True:
        d=[68,72,1,68,2,62,72][k%7];task=Display(d)
        try:
            r=task.play(k,d)
            with open('live.jsonl','a') as f:print(json.dumps(r),file=f)
        finally:task.close()
        k+=1
