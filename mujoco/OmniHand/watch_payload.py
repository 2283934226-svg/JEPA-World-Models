"""Live replay and video of the same held-out payload trials."""
from tune_load import FINAL as ROOT
from payload import Weighted, AREA, RADIUS, mj, np, json, argparse, scenarios, LEVELS
from export_wide import Recorder, export


class Display(Weighted):
    def payload_overlay(self,scene):
        # A fill indicator for the viewer only. It is never rendered into the sensor.
        ml = self.trial.fill
        if ml<=0:
            return
        b=self.trial.data.body("teacup")
        h=ml*1e-6/AREA
        surface=b.xpos+b.xmat.reshape(3,3)[:,2]*(h-.025)
        mj.mjv_initGeom(scene.geoms[scene.ngeom],mj.mjtGeom.mjGEOM_CYLINDER,
                        np.array([RADIUS-.0004,.0005,0]),surface,b.xmat,
                        [.08,.58,1.,.9])
        scene.ngeom+=1

    def status(self):
        f=self.trial.feedback
        est="--" if f.estimate is None else f"{f.estimate*1000/9.81:.0f}"
        ml=self.trial.fill
        name=["Cup","Pen","Block"][self.i]
        fill=f" + {ml:.0f} mL" if self.i==0 else ""
        self.heading=f"{name}{fill} | {self.g} g total | estimated {est} g | force feedback"

    def draw(self,phase,snap,worst):
        self.status()
        return super().draw(phase,snap,worst)


class Video(Recorder,Display):
    def draw(self,phase,snap,worst):
        self.status()
        self.title=self.heading
        return super().draw(phase,snap,worst)


def sequence(task,video=False):
    jobs=scenarios(68715,LEVELS,10)
    gains=json.loads((ROOT/"gains.json").read_text())
    rows=json.loads((ROOT/"feedback.json").read_text())
    for j in [0,3,5,6,70,72,100,103]:
        if not task.window.is_running():
            break
        c,g=jobs[j]
        task.i,task.g=c[0],g
        if video:
            task.view.lookat[:]=[0,.035,.08]
            task.view.distance,task.view.elevation=.56,-32
            task.view.azimuth=rows[j]["params"][10]+[145,105,145][task.i]
        row=task.test((c,g,gains),"Feedback")
        print(g,row["estimated_g"],row["reason"],flush=True)
        assert row["reason"]==rows[j]["reason"]


def main():
    from mujoco import viewer
    task=Display()
    with viewer.launch_passive(task.trial.model,task.trial.data,show_left_ui=False,show_right_ui=False) as w:
        task.window=w
        w.opt.geomgroup[3]=0
        w.opt.sitegroup[4]=1
        w.cam.lookat[:]=[0,.035,.08]
        w.cam.distance,w.cam.elevation=.56,-32
        while w.is_running():
            sequence(task)
    task.camera.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--video",action="store_true")
    if parser.parse_args().video:
        export(Video(),ROOT/"loads.webm",lambda t:sequence(t,True))
    else:
        main()
