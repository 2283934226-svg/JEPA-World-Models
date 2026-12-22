from collect import *
from export_wide import Recorder
win='OmniHand 3 | V7 adaptive grasp | Q to close'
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
        for y,txt in [(31,f'{self.caption}  |  {d} mm   {g} g   friction {mu:.2f}  |  RGB {self.est:.1f} mm'),(599,f'Approach {p[11]:.0f} deg  |  Roll {p[12]+math.degrees(q[self.adr]):+.1f}   Pitch change {math.degrees(q[self.pitch]):+.1f}  |  Thumb {math.degrees(q[self.links[0]]):.1f}   Index {math.degrees(q[self.links[1]]):.1f} deg'),(628,tail('extra.log')+'   '+tail('fit.log')),(655,tail('summary.txt') or 'V7  /  cyan: thumb    yellow: fingers    red: overlap limit   |   Q closes viewer')]:
            cv2.putText(frame,txt,(12,y),0,.59 if y==31 else .53,(97,242,205) if y!=599 else (255,225,160),1,cv2.LINE_AA)
        if hasattr(self,'sink'):self.sink.write(frame.tobytes());return
        cv2.imshow(win,frame[:,:,::-1])
        if cv2.waitKey(21) in [27,113] or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
    def show(self,s,i,j,label):
        case=scenes(s)[i]
        self.caption=f'{label} #{i+1} P{j}'
        self.view.azimuth=library()[j,10]+125
        r=self.run7(case,j,self.caption)
        print(self.caption,self.conditions,r['reason']);return r
    def close(self):
        self.camera.close();self.render.close()
if __name__=='__main__':
    d=None;cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1440,1008)
    try:
        k=0
        while True:
            s='test' if Path('testplans.json').exists() else 'valid' if Path('validplans.json').exists() else 'train'
            n=len(scenes(s))//4
            i=[2,3,0,1][k%4]*n+((k//4*5+[8,2,6,3][k%4])%n)
            diameter=scenes(s)[i][3]
            if not d or d.d!=diameter:
                if d:d.close()
                d=Display(diameter)
            j=[4,2,6,7,8,9][k%6];label='SAMPLE'
            if s!='train':
                ep,plans=json.loads(Path(s+'plans.json').read_text());j=plans[i];label=f'{s.upper()} E{ep}'
            d.show(s,i,j,label);k+=1
    finally:
        if d:d.close()
        cv2.destroyAllWindows()
