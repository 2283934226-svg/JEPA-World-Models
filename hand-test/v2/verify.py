from task import *
from collections import Counter
def job(r):
    return (r['id'],(1,np.array(r['spawn']),np.array(r['target'])),r['mass_g'],r['a'])
def read(name):
    return list(map(json.loads,Path(name+'.jsonl').read_text().splitlines()))
def video(t):
    t.view.lookat[:]=[0,.035,.08]
    t.view.distance,t.view.elevation,t.view.azimuth=.54,-30,375
    chosen=read('chosen')
    base=read('test')[::5]
    for a,b in [(False,True),(True,False),(False,False)]:
        i=next((i for i,x in enumerate(chosen) if x['passed']==b and base[i]['passed']==a and x['a']!=base[i]['a']),None)
        if i is None:continue
        for label,r in [('Baseline',base[i]),('Fast-JEPA',chosen[i])]:
            t.tag=label
            rr=run(job(r),t)
            print('视频',i,label,r['reason'],rr['reason'])
class Clip(Film):
    def status(self):
        super().status()
        self.label=self.tag+' #'+str(self.number)
    def execute(self,*args):
        self.number=self.label.split()[-1]
        return super().execute(*args)
if __name__=='__main__':
    while not Path('chosen.jsonl').exists():time.sleep(1)
    chosen=read('chosen')
    with mp.get_context('spawn').Pool(8,initializer=init) as pool:
        rows=batch(pool,'recheck',[job(r) for r in chosen])
    print('重跑结果一致',sum(a['reason']==b['reason'] for a,b in zip(chosen,rows)),'/48')
    print('配对',Counter((x['passed'],y['passed']) for x,y in zip(read('test')[::5],chosen)))
    print('超限接触',Counter(x['collision'] for x in chosen if x['collision']))
