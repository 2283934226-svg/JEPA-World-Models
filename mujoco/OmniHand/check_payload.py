"""Validate mass properties against MuJoCo recompilation, and feedback consistency."""
from payload import Weighted, AREA, RADIUS, rotation, cases, np, mj, ROOT, json
from complex_grasp import geometry, build, KIND


def tensor(b):
    axes=rotation(b.iquat)
    return axes@np.diag(b.inertia)@axes.T


def check():
    sim=Weighted()
    try:
        for fill in (20.,60.,90.,95.):
            def ref(spec):
                geometry(spec)
                h=fill*1e-6/AREA
                spec.body("teacup").add_geom(type=KIND.mjGEOM_CYLINDER,
                    size=[RADIUS,h/2,0],pos=[0,0,-.025+h/2],mass=fill*.001,
                    contype=0,conaffinity=0,rgba=[0,0,0,0])
            expected=build(camera=True,configure=ref)
            sim.weigh(0,74+fill)
            a,b=expected.body("teacup"),sim.trial.model.body("teacup")
            np.testing.assert_allclose(a.mass,b.mass)
            np.testing.assert_allclose(a.ipos,b.ipos,atol=1e-9)
            np.testing.assert_allclose(tensor(a),tensor(b),atol=1e-9)
        print("Mass, COM, inertia agree with separately compiled payloads.")
        gains=json.loads((ROOT/"gains.json").read_text())
        for grams in (74,134,164):
            c=cases(773,[0],1)[0]
            row=sim.test((c,grams,gains))
            sim.trial.model.opt.disableflags|=int(mj.mjtDisableBit.mjDSBL_MIDPHASE)
            alt=sim.test((c,grams,gains))
            sim.trial.model.opt.disableflags=0
            print(grams,row["reason"],alt["reason"],row["max_overlap_mm"],alt["max_overlap_mm"])
            assert row["reason"]==alt["reason"]
    finally:
        sim.camera.close()


if __name__=="__main__":
    check()
