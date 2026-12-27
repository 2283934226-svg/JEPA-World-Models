from pathlib import Path
import zipfile,hashlib
root=Path(__file__).resolve().parent.parent
def files():
    for group in ('precontact','motion_jepa'):
        for p in sorted((root/group).iterdir()):
            if not p.is_file():continue
            if group=='precontact' and p.name in ('probe.py','probe_video.py','timing.py'):continue
            if p.suffix in ('.sh','.py','.json','.jsonl','.npz','.pt','.csv','.md','.pdf','.webm') or p.name in ('train.log','record.log','closed_new.log','closed_old.log','video_new.log','versions.txt','status'):yield p
    for f in ['filter_rank/closed_new.jsonl','filter_rank/closed_old.jsonl','omnihand-vla/lib_cov.npy','omnihand-vla/lib_library.npy','omnihand-vla/lib_meta.json']:yield root/f
out=root/'OmniHand3-Precontact-20261227.zip'
h=lambda x:hashlib.sha256(x).hexdigest()
manifest={}
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in files():
        path=str(f.relative_to(root));buf=f.read_bytes()
        manifest[path]=h(buf);z.writestr(path,buf)
    z.writestr('SHA256SUMS.txt',''.join(v+'  '+k+'\n' for k,v in manifest.items()))
    z.writestr('归档说明.txt','请先查看 precontact/OmniHand3-Precontact.pdf、precontact/new.webm 和 precontact/README.md。motion_jepa 为上一轮闭合调速实验。filter_rank 和 omnihand-vla 只包含本轮需要的计划与动作库。未包含虚拟环境和原始机器人资产。')
with zipfile.ZipFile(out) as z:
    assert z.testzip()==None
    for k,v in manifest.items():assert h(z.read(k))==v
print(len(manifest),out.stat().st_size,h(out.read_bytes()))
