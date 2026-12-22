from audit import *
import zipfile
name='OmniHand3-evidence.zip'
with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED) as z:
 for p in [*Path('.').glob('*.csv'),*Path('.').glob('*.pdf'),early/'paired-180.csv',early/'OmniHand3-20261221.pdf','audit.py']:
  z.write(p,Path(p).name)
 for folder in [root, root/'v2',root/'v3']:
  for p in sorted(folder.iterdir()):
   if p.suffix in ('.csv','.jsonl','.json','.md','.webm','.pt','.py','.sh') or p.name in ['progress.log','train.log','summary.txt']:
    z.write(p,str(p.relative_to('..')))
 z.writestr('说明.txt','V1 位于 hand-test 根目录，V2A 对应 v2/results.csv，V2B 对应 v2/confirmation.csv，V3 对应 v3/results.csv。paired.csv 中每组的场景编号与原始数据一致。1 表示通过或为真，0 表示失败或为假。CSV 空格表示未记录或不适用。包含训练与评测脚本、权重、轨迹和精选视频。运行训练依赖原有 OmniHand 工程、Fast-JEPA 仓库和本机环境，未打包环境。audit.py 是原项目报告目录下使用的核对脚本，路径按原工作区配置。')
with zipfile.ZipFile(name) as z:assert z.testzip() is None; print(len(z.namelist()))
