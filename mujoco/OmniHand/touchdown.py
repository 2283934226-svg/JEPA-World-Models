from side_grasp import ROOT,WIDE,BASE,np,cases,mp,init,run,json

if __name__=="__main__":
    original = np.load(ROOT/"horizontal.npy")
    p = np.r_[original,1.]
    p[9] = np.arctanh((.046-.026)/.025)
    tests = cases(31725,[WIDE],30)
    with mp.get_context("spawn").Pool(10,initializer=init) as pool:
        rows = pool.map(run,[(case,params) for params in [BASE,original,p] for case in tests],chunksize=1)
    counts = [sum(r["passed"] for r in rows[i:i+30]) for i in range(0,90,30)]
    print(counts)
    np.save(ROOT/"touchdown.npy",p)
    (ROOT/"touchdown.json").write_text(json.dumps(dict(seed=31725,order=["top","side","touchdown"],passed=counts,rows=rows),indent=2))
