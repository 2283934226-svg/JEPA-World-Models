"""Matched pre- and post-optimization trials with live contacts and measured load."""
from optimize_grasp import Optimized,OUT,LEVELS,scenarios,np,json
from export_wide import Recorder,export
import argparse


class Comparison(Optimized):
    def status(self):
        super().status()
        self.heading=self.label+" | "+self.heading.split(" | force feedback")[0]


class Movie(Recorder,Comparison):
    def draw(self,phase,snap,worst):
        self.status()
        self.title=self.heading
        return super().draw(phase,snap,worst)


def sequence(task,video):
    jobs=scenarios(17334,LEVELS,10)+scenarios(17934,[[169],[12,16,22],[]],10)
    task.timing=json.loads((OUT/'timing.json').read_text())
    params=np.load(OUT/"offsets.npy")
    rows={k:json.loads((OUT/(k+".json")).read_text()) for k in ("reference","selected")}
    # Show matched changes and one unresolved failure, rather than hiding misses.
    def example(shape,improved,fallback):
        return next((i for i,(old,new) in enumerate(zip(rows["reference"],rows["selected"]))
                     if old["shape"]==shape and not old["passed"] and new["passed"]==improved),fallback)
    chosen=[example("teacup",True,6),example("pen",True,70),example("pen",False,71),5,103]
    for n in chosen:
        for mode,p in [("reference",None),("selected",params)]:
            if not task.window.is_running():
                return
            case,g=jobs[n]
            task.label=mode.upper()
            if video:
                task.view.lookat[:]=[0,.035,.08]
                task.view.distance,task.view.elevation=.56,-30
                task.view.azimuth=rows[mode][n]["params"][10]+[145,105,145][case[0]]
            r=task.trial_run((case,g,p),mode)
            print(n,mode,g,r["reason"],flush=True)
            assert r["reason"]==rows[mode][n]["reason"]


def main():
    from mujoco import viewer
    task=Comparison()
    with viewer.launch_passive(task.trial.model,task.trial.data,show_left_ui=False,show_right_ui=False) as w:
        task.window=w
        w.opt.geomgroup[3]=0
        w.opt.sitegroup[4]=1
        w.cam.lookat[:]=[0,.035,.08]
        w.cam.distance,w.cam.elevation=.56,-30
        while w.is_running():
            sequence(task,False)
    task.camera.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--video",action="store_true")
    if parser.parse_args().video:
        export(Movie(),OUT/"comparison.webm",lambda task:sequence(task,True))
    else:
        main()
