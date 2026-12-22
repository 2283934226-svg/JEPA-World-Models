import faulthandler
faulthandler.dump_traceback_later(10,repeat=True)
import side
side.setup()
print('loaded')
print(side.render(('ppo',1)))
