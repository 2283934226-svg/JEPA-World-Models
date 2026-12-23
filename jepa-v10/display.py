from search import *
from export_wide import Recorder
win='OmniHand 3 | V10 chopstick bundle | Q to close'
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
        self.view.distance=.52;self.view.elevation=-29;self.frames=0
    def write(self,img):
        p=self.p;q=self.trial.data.qpos
        d,g,mu=self.conditions
        frame=np.full((672,960,3),[15,27,43],np.uint8);frame[:576]=img;frame[:48]=[15,27,43]
        slip,force,corr,wr,wp=self.meter
        obj={1:'1 chopstick',2:'2 chopsticks'}.get(d,f'Cylinder {d} mm')
        for y,txt in [(31,f'{self.caption}  |  {obj}   {g} g each   friction {mu:.2f}'),(599,f'Stick 1 slip {slip:.2f} mm  |  Normal force {force:.2f} N  |  Grip correction {math.degrees(corr):+.2f} deg'),(628,f'Roll {p[12]+math.degrees(q[self.adr]):+.1f}   Pitch {math.degrees(q[self.pitch]):+.1f}   |  Feedback roll {wr:+.2f}   pitch {wp:+.2f} deg'),(655,tail('training.log')[:88]+'   |   Q closes viewer')]:
            cv2.putText(frame,txt,(12,y),0,.59 if y==31 else .53,(97,242,205) if y!=599 else (255,225,160),1,cv2.LINE_AA)
        if hasattr(self,'sink'):self.sink.write(frame.tobytes());return
        cv2.imshow(win,frame[:,:,::-1])
        if cv2.waitKey(21) in [27,113] or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
    def close(self):
        self.camera.close();self.render.close()
    def play(self,k,c,name,v):
        self.caption=f'{name.upper()} {v[0]:+.0f} mm'
        self.view.azimuth=45 if k%2==0 else 135
        r=trial(self,c,v,self.caption)
        print(k,name,r['reason'],r['both_air'],r['both_contact']);return r
if __name__=='__main__':
    cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1440,1008)
    k=0;t=Display(2)
    try:
        while True:
            name=['front','middle','near'][k%3]
            if Path('policy.json').exists():v=json.load(open('policy.json'))[name]
            else:v=[dict(front=64,middle=0,near=36)[name]]+[0.]*16+[.008]
            r=t.play(k,scene(95000,k//3),name,v)
            with open('live.jsonl','a') as f:print(json.dumps(r),file=f)
            k+=1
    finally:t.close()
