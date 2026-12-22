from compare import *
import cv2,compare
from export_wide import Recorder
class Small(Recorder,tc.Task):
    def __init__(self):
        tc.Task.__init__(self)
        self.window=self
        self.render=tc.mj.Renderer(self.trial.model,height=480,width=640)
        self.view=tc.mj.MjvCamera()
        self.view.lookat[:]=[-.005,.055,.095]
        self.view.distance,self.view.azimuth,self.view.elevation=.52,155,-22
        self.frames=0
    def episode(self,*args,**kwargs):return tc.Task.episode(self,*args,**kwargs)
def show(t,suite,i,mode):
    if suite=='heavy':
        t.view.lookat[:]=[0,.035,.08]
        t.view.distance,t.view.elevation=.56,-30
        t.view.azimuth=ref[i]['params'][10]+[145,105,145][jobs[i][0][0]]
    return trial((suite,i,mode),t)
if __name__=='__main__':
    setup()
    small,large=Small(),Movie()
    name='MuJoCo | matched A/B replay | Q to close'
    def write(img):
        img[:48]=[18,25,33]
        cv2.putText(img,caption,(12,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(95,247,211),1,cv2.LINE_AA)
        cv2.imshow(name,img[:,:,::-1])
        if cv2.waitKey(29) in (27,113) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
    small.write=large.write=write
    Path('switch').touch()
    try:
        for suite,i in [('ppo',0),('ppo',1),('heavy',27),('heavy',70),('heavy',102),('ppo',32),('heavy',151),('heavy',89),('heavy',107)]:
            for mode in ['base','JEPA']:
                desc=tc.LABELS[tests[i][0]] if suite=='ppo' else ref[i]['shape']+' '+str(jobs[i][1])+' g'
                caption=('PPO' if suite=='ppo' else 'Optimized')+(' + Fast-JEPA' if mode=='JEPA' else ' baseline')+f' | case {i+1} | {desc}'
                print(caption,show(small if suite=='ppo' else large,suite,i,mode)['reason'])
    finally:
        for t in [small,large,compare.small,compare.large]:
            t.camera.close()
            if hasattr(t,'render'):t.render.close()
        cv2.destroyAllWindows()
