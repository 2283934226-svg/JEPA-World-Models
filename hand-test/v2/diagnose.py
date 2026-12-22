from task import *
import inspect
t=Task()
print(t.__class__.mro(),type(t.trial),inspect.getfile(t.trial.run))
for j in jobs(88501,1,[[0,0,0,0,0,0,0],[0,0,0,0,0,32,.2]]):
    x=run(j,t)
    print(t.trial.release_plan,x['trace'][-1][:3])
t.camera.close()
