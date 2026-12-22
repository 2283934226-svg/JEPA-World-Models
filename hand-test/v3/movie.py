from task import *
from collections import Counter
def job(r):
    return (r['id'],(1,np.array(r['spawn']),np.array(r['target'])),r['mass_g'],r['a'])
def read(name):
    return list(map(json.loads,Path(name+'.jsonl').read_text().splitlines()))
class RankedFilm(Film):
    def status(self):
        super().status()
        self.heading=self.tag+' | '+self.heading
def show(t):
    t.view.lookat[:]=[0,.035,.08]
    t.view.distance,t.view.elevation,t.view.azimuth=.54,-30,375
    chosen=read('chosen')
    base=read('test')[::5]
    samples=[]
    for a,b in [(False,True),(True,False),(False,False),(True,True)]:
        i=next((i for i,x in enumerate(chosen) if x['passed']==b and base[i]['passed']==a and x['a']!=base[i]['a']),None)
        if i is not None:
            samples.extend([('Baseline',base[i]),('Fast-JEPA',chosen[i])])
    if not samples: samples=[("Fast-JEPA",chosen[0])]
    if not any(r['passed'] for _,r in samples) and any(r["passed"] for r in chosen):
        samples.append(('Fast-JEPA',next(r for r in chosen if r['passed'])))
    for label,r in samples:
        t.tag=label
        rr=run(job(r),t)
        print('视频',r['id'],label,r['reason'],rr['reason'])
if __name__=='__main__':
    while not Path('chosen.jsonl').exists():time.sleep(1)
    export(RankedFilm(),Path('comparison.webm'),show)
