from models.coexnet.myCoEx import myCoEx
from models.coexnet.CoEx import CoEx
from models.acvnet.acv import ACVNet
from models.hitnet.hit_net_sf import HITNet_SF
import torch
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.coexnet.submodules.Submodule import SubModule
import os
import torch.backends.cudnn as cudnn

cudnn.benchmark = True
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
# model=myCoEx()
from models.coexnet.g2l_refine import G2l
model =G2l()
# model=torch.jit.script(myCoEx()).cuda()
# model = HITNet_SF()
model=model.cuda()
model=model.eval()

total=0

for i in range(100):
    # x=torch.randn(1,3,544,960)
    # y=torch.randn(1,3,544,960)
    x=torch.randn(1,3,1248,384)
    y=torch.randn(1,3,1248,384)
    x=x.cuda()
    y=y.cuda()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result=model(x,y)
    end.record()
    torch.cuda.synchronize()
    runtime = start.elapsed_time(end)
    fps = runtime
    if i>=5:
        total+=fps
    print(fps)
print("avg:{}".format(total/95))