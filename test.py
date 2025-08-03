from models.coexnet.myCoEx import myCoEx
from models.coexnet.CoEx import CoEx
from models.acvnet.acv import ACVNet
import torch
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.coexnet.submodules.Submodule import SubModule
import os
import torch.backends.cudnn as cudnn
import argparse
# from nets.aanet import AANet

# cudnn.benchmark = True
# os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
# model=myCoEx()
# model=model.cuda()
# model=model.eval()

# total=0

# for i in range(100):
#     x=torch.randn(1,3,384,1248)
#     y=torch.randn(1,3,384,1248)
#     x=x.cuda()
#     y=y.cuda()
#     start = torch.cuda.Event(enable_timing=True)
#     end = torch.cuda.Event(enable_timing=True)
#     start.record()
#     result=model(x,y)[0]
#     end.record()
#     torch.cuda.synchronize()
#     runtime = start.elapsed_time(end)
#     fps = 1000/runtime
#     total+=fps
#     print(fps)
# print("avg:{}".format(total/100))

from thop import profile
from thop import clever_format
from models.hitnet.hit_net_sf import HITNet_SF
# from models.acvnet.acv import ACVNet
from models.acvnet.acv_small import ACVNet
from models.coexnet.PSMNet import PSMNet
from gwcnet.gwcnet import GwcNet
# from ganet.GANet11 import GANet
from stereonet.stereonet import StereoNet
from acvnet.Fast_ACV import Fast_ACVNet
from acvnet.Fast_ACV_plus import Fast_ACVNet_plus
from deepmodels.deeppruner import DeepPruner
from core.igev_stereo import IGEVStereo
from nets.aanet import AANet

if __name__=="__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--restore_ckpt', help="restore checkpoint", default='./pretrained_models/sceneflow/sceneflow.pth')
    parser.add_argument('--save_numpy', action='store_true', help='save output as numpy arrays')
    parser.add_argument('-l', '--left_imgs', help="path to all first (left) frames", default="./demo-imgs/*/im0.png")
    parser.add_argument('-r', '--right_imgs', help="path to all second (right) frames", default="./demo-imgs/*/im1.png")

    # parser.add_argument('-l', '--left_imgs', help="path to all first (left) frames", default="/data/Middlebury/trainingH/*/im0.png")
    # parser.add_argument('-r', '--right_imgs', help="path to all second (right) frames", default="/data/Middlebury/trainingH/*/im1.png")
    # parser.add_argument('-l', '--left_imgs', help="path to all first (left) frames", default="/data/ETH3D/two_view_training/*/im0.png")
    # parser.add_argument('-r', '--right_imgs', help="path to all second (right) frames", default="/data/ETH3D/two_view_training/*/im1.png")
    parser.add_argument('--output_directory', help="directory to save output", default="./demo-output/")
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--valid_iters', type=int, default=32, help='number of flow-field updates during forward pass')

    # Architecture choices
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128]*3, help="hidden state and context dimensions")
    parser.add_argument('--corr_levels', type=int, default=2, help="number of levels in the correlation pyramid")
    parser.add_argument('--corr_radius', type=int, default=4, help="width of the correlation pyramid")
    parser.add_argument('--n_downsample', type=int, default=2, help="resolution of the disparity field (1/2^K)")
    parser.add_argument('--n_gru_layers', type=int, default=3, help="number of hidden GRU levels")
    parser.add_argument('--max_disp', type=int, default=192, help="max disp of geometry encoding volume")
    
    args = parser.parse_args()

    # model = myCoEx()
    # model = AANet()
    # model = HITNet_SF()
    # model = ACVNet()
    # model = PSMNet()
    # model = GwcNet(192,True)
    # model = GANet()
    # model = StereoNet(1,"subtract")
    # model = CoEx()
    # model = Fast_ACVNet()
    # model = Fast_ACVNet_plus()
    model = DeepPruner()
    # model = IGEVStereo(args)

    model=model.cuda()
    model=model.eval()
    # x=torch.randn(1,3,384,1248)
    # y=torch.randn(1,3,384,1248)
    
    for i in range(10):
        x=torch.randn(1,3,384,1280).cuda()
        y=torch.randn(1,3,384,1280).cuda()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result=model(x,y)
        end.record()
        torch.cuda.synchronize()
        runtime = start.elapsed_time(end)
        print("{}:{}".format(i,runtime))
    # result = model(x,y)[0]
    # total_params = sum(p.numel() for p in model.parameters())
    # print(f"模型的总参数数量: {total_params}")
    # print(result.shape)
    x=torch.randn(1,3,384,1280).cuda()
    y=torch.randn(1,3,384,1280).cuda()
    # 计算 FLOPs 和参数量
    flops, params = profile(model, inputs=(x,y))

    # 使用 clever_format 将 FLOPs 和参数格式化为易读的形式
    flops, params = clever_format([flops, params], "%.3f")

    print(f"FLOPs: {flops}")
    print(f"Params: {params}")
