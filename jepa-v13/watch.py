from experiment import *
from export_wide import Recorder
import mujoco as mj,cv2,csv
WIN='OmniHand 3 | V13 ellipsoid + capsule | Q close'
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
        for y,s in [(31,f'{self.caption}  |  {no.ALL_NAMES[self.obj]}   {g} g   friction {mu:.2f}'),(603,status()+'   |   Q closes viewer'),(630,'Cyan: thumb    Yellow: other fingers    Red: penetration limit')]:
            cv2.putText(frame,s,(14,y),0,.62,(97,242,205),1,cv2.LINE_AA)
        cv2.imshow(WIN,frame[:,:,::-1])
        if cv2.waitKey(22) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
def status():
    if Path("fitstatus").exists():return Path("fitstatus").read_text()
    lines=Path('progress.log').read_text().splitlines() if Path('progress.log').exists() else []
    return lines[-1][:76] if lines else 'V13   /   initial trials'
if __name__=='__main__':
    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1344,904)
    k=0
    while True:
        i=39+k%2;idx=(k//2)%18
        c=scenes(i,136000,18)[idx]
        a=np.r_[base[[6,0,4,7,1,8][k%6]],np.zeros(4)]
        label='PROBE'
        for name in ['shortlist','selected']:
            if Path(name+'.json').exists():
                g=json.load(open(name+'.json'))[str(i)]
                a=np.array(g[idx%len(g)]);label='JEPA TEST' if name=='selected' else 'SEARCH'
        d=Player(i)
        try:
            d.v[10:14]=a[21:];d.view.azimuth=a[10]+125
            d.caption=f'{label} #{idx+1} tilt {a[11]:.0f} yaw {a[10]:.0f}'
            r=run_action(d,c,a[:21],d.caption);print(i,d.caption,r['reason'])
        finally:d.render.close();d.camera.close()
        k+=1
