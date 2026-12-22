from task import *
if __name__=='__main__':
    rng=np.random.default_rng(721)
    with mp.get_context('spawn').Pool(12,initializer=init) as pool:
        scale=np.array([.75,2.,.85,.026,.55,5.,.18])
        def sample(center):
            return np.clip(rng.normal(center,scale),[-2,-5,-2,-.065,-1.6,-14,-.5],[2,5,2,.065,1,8,.5]).tolist()
        acts=[[0.]*7]+[sample([0,0,0,0,-.45,-4,0]) for _ in range(31)]
        R=batch(pool,'search',jobs(88502,6,acts))
        def score(j):
            return sum(4*x['passed']+x['objective']*.4-.25*min(2,x['max_relative_slip_mm']/6) for x in R[j::len(acts)])
        top=sorted(range(len(acts)),key=score,reverse=True)[:5]
        print('Top',[(j,round(score(j),1)) for j in top])
        scale*=.47
        acts=[acts[j] for j in top]+[sample(acts[top[i%4]]) for i in range(15)]
        R=batch(pool,'refine',jobs(88503,9,acts))
        top=sorted(range(len(acts)),key=score,reverse=True)[:5]
        print('Refined',[(j,round(score(j),1)) for j in top])
        Path('actions.json').write_text(json.dumps([[0.]*7]+[acts[j] for j in top if any(acts[j])]))
