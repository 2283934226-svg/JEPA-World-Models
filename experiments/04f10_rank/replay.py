from pathlib import Path
import json
get=lambda k:Path('live/'+k+'.json').read_text()
C=json.loads(get('samples'))
A=json.loads(get('answers'))
assert len(C)==6 and len(A)==5 and all(len(r)==6 for r in A.values())
assert all(sum(t>0 for t in c['first'])==1 and all(len(p)==161 for p in c['pos']) for c in C)
Path('replay.html').write_text(Path('template.html').read_text().replace('__SAMPLES__',get('samples')).replace('__ANSWERS__',get('answers')))
