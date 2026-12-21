from side_grasp import Side, ROOT, WIDE, cases, np, json
from export_wide import Recorder, export


class SideRecorder(Recorder,Side):
    pass


def sample(task):
    params = np.load(ROOT/"touchdown.npy")
    task.view.lookat[:] = [0,.03,.075]
    task.view.distance,task.view.azimuth,task.view.elevation = .57,params[10],-18
    rows = json.loads((ROOT/"touchdown.json").read_text())["rows"][-30:]
    for i,case in enumerate(cases(31725,[WIDE],3)):
        task.view.azimuth = params[10]+[145,205,115][i]
        row = task.run((case,params),"SIDE")
        assert row["passed"]==rows[i]["passed"]


if __name__=="__main__":
    export(SideRecorder(),ROOT/"side.webm",sample)
