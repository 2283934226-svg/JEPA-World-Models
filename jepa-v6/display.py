from collect import *
from export_wide import Recorder
win='OmniHand 3 | V6 wrist rotation + side grasp | Q to close'
def tail(name):
    f=Path(name)
    if f.exists():
        lines=f.read_text().splitlines()
        if lines:return lines[-1]
    return ''
class Display(Wrist,Recorder):
    def __init__(self):
        Wrist.__init__(self)
        self.window=self
        self.render=mj.Renderer(self.trial.model,height=480,width=640)
        self.view=mj.MjvCamera();self.view.lookat[:]=[0,.045,.095]
        self.view.distance=.65;self.view.elevation=-19;self.frames=0
    def write(self,img):
        p=self.p;angle=p[12]+np.rad2deg(self.trial.data.qpos[self.adr])
        img[:48]=[15,27,43]
        frame=np.full((640,960,3),[15,27,43],np.uint8);frame[:576]=img
        for y,txt in [(31,f'{self.caption}  |  tilt {p[11]:.0f}  yaw {p[10]:.0f}  |  wrist {angle:+.1f} deg'),(602,tail('sampling.log')+'   '+tail('fit.log')),(627,tail('summary.txt') or 'V6  /  cyan: thumb    yellow: fingers    |    Q closes this window')]:
            cv2.putText(frame,txt,(13,y),0,.59 if y==31 else .52,(97,242,205),1,cv2.LINE_AA)
        if hasattr(self,'sink'):self.sink.write(frame.tobytes());return
        cv2.imshow(win,frame[:,:,::-1])
        if cv2.waitKey(21) in [27,113] or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
    def show(self,split,index,j,label):
        case=scenes(split)[index];p=library(case[0])[j]
        self.caption=f'{label} #{index+1} {LABELS[case[0]]} P{j}'
        self.view.azimuth=p[10]+125
        r=self.run6(case,p,self.caption)
        print(self.caption,r['reason']);return r
if __name__=='__main__':
    d=Display();cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1440,960)
    try:
        k=0
        while True:
            s='test' if Path('testplans.json').exists() else 'valid' if Path('validplans.json').exists() else 'train'
            i=(k//6*5+[0,0,0,2,1,3][k%6])%len(scenes(s))
            j=[2,3,1,5,4,0][k%6];label='SAMPLE'
            if s!='train' and k%2==0:
                ep,plans=json.loads(Path(s+'plans.json').read_text());j=plans[i];label=f'{s.upper()} E{ep}'
            d.show(s,i,j,label);k+=1
    finally:
        d.camera.close();d.render.close();cv2.destroyAllWindows()
