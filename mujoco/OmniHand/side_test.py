"""Compare the overhead policy with side-grasp inclinations on matched RGB cases."""
from side_grasp import Side, BASE, ROOT, WIDE, np, json, mp, init, run, cases
import argparse


def evaluate():
    side = np.load(ROOT/"horizontal.npy")
    tests = cases(8754,[WIDE],20)
    jobs = [(case,BASE) for case in tests]
    for angle in [30,45,60,75,90]:
        params = side.copy()
        params[11] = angle
        jobs.extend((case,params) for case in tests)
    with mp.get_context("spawn").Pool(10,initializer=init) as pool:
        rows = pool.map(run,jobs,chunksize=1)
    result = {}
    for i,angle in enumerate([0,30,45,60,75,90]):
        subset = rows[i*20:i*20+20]
        result[angle] = sum(r["passed"] for r in subset)
    (ROOT/"evaluation.json").write_text(json.dumps(dict(seed=8754,per_angle=20,passed=result,rows=rows),indent=2))
    print(result,flush=True)


def play():
    from mujoco import viewer
    task = Side()
    params = np.load(ROOT/"touchdown.npy")
    seed = 31725
    with viewer.launch_passive(task.trial.model,task.trial.data,show_left_ui=False,show_right_ui=False) as w:
        task.window = w
        w.opt.geomgroup[3]=0
        w.opt.sitegroup[4]=1
        w.cam.lookat[:] = [0,.03,.075]
        w.cam.distance,w.cam.azimuth,w.cam.elevation = .57,params[10]+145,-18
        while w.is_running():
            for case in cases(seed,[WIDE],30):
                if not w.is_running():
                    break
                task.run((case,params),"REPLAY")
            seed += 1
    task.camera.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--play",action="store_true")
    if parser.parse_args().play:
        play()
    else:
        evaluate()
