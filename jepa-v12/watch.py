from experiment import *
from export_wide import Recorder
import mujoco as mj,cv2,csv
WIN='OmniHand 3 | V12 replay - NN vs JEPA | Q close'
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
        for y,s in [(31,f'{self.caption}  |  {no.ALL_NAMES[self.obj]}   {g} g   friction {mu:.2f}'),(603,'V12 TEST REPLAY    |    NN 49/72      JEPA 44/72     |    Q closes viewer'),(630,'Cyan: thumb    Yellow: other fingers    Red: penetration limit')]:
            cv2.putText(frame,s,(14,y),0,.62,(97,242,205),1,cv2.LINE_AA)
        cv2.imshow(WIN,frame[:,:,::-1])
        if cv2.waitKey(22) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
if __name__=='__main__':
    rows=list(csv.DictReader(open('paired.csv')))
    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1344,904)
    k=0
    while True:
        for i in [35,37,40,39,33,34,36,38]:
            group=sorted(rows[(i-33)*9:(i-32)*9],key=lambda a:(a['NN_pass']==a['V12_pass'],a['V12_plan']=='0'))
            row=group[k%9];index=int(row['case']);c=scenes(i,128000,9)[index]
            acts=candidates(int(lib.nearest(no.geom_feature(i))[0]))
            d=Player(i)
            try:
                for label in (['NN','V12'] if row['V12_plan']!='0' else ['NN + V12']):
                    key='NN' if label!='V12' else label
                    j=int(row[key+'_plan']);d.view.azimuth=acts[j,10]+125
                    d.caption=f"{label.replace('V12','JEPA')} scene {index+1}  P{j}"
                    r=run_action(d,c,acts[j],d.caption)
                    print(i,d.caption,r['reason'])
                    assert str(r['passed'])==row[key+'_pass']
            finally:d.render.close();d.camera.close()
        k+=1
