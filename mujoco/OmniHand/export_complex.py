"""Replay one paired test per object with RGB-D localization and force overlays."""
from complex_grasp import Complex, DIR, cases, json
from export_wide import Recorder, export


class ComplexRecorder(Recorder,Complex):
    def draw(self,phase,snap,worst):
        self.title=self.heading
        return super().draw(phase,snap,worst)


def sample(task):
    task.view.lookat[:]=[0,.035,.08]
    task.view.distance,task.view.elevation=.56,-24
    tests=cases(61092,range(3),20)
    rows=json.loads((DIR/"final_test.json").read_text())
    first_fail=next(j for j in range(1,len(rows),3) if not rows[j]["passed"])
    first_pass=next(j for j in range(1,len(rows),3) if rows[j]["passed"])
    for j in [0,2,first_fail,first_pass]:
        task.view.azimuth=rows[j]["params"][10]+[145,105,145][j%3]
        row=task.attempt(tests[j],"final","AUTO")
        print(row["shape"],row["reason"],flush=True)
        assert row["passed"]==rows[j]["passed"]


if __name__=="__main__":
    export(ComplexRecorder(),DIR/"final.webm",sample)
