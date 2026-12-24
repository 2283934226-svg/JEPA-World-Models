"""在全部 13 种物体上训练几何条件化候选生成器，保存 geo_gen.pt。"""
import os
import sys

import torch

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)
from geo_gen import train  # noqa: E402
from multi import OBJ_IDS  # noqa: E402

net, loss = train(OBJ_IDS, steps=4000)
torch.save(dict(net=net.state_dict(), loss=loss), os.path.join(config.ROOT, "geo_gen.pt"))
print("saved geo_gen.pt  train loss", loss)
