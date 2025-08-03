import argparse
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
# from models.coexnet.myCoEx import myCoEx as stereonet
# from models.coexnet.CoEx import CoEx as stereonet
# from acvnet.Fast_ACV_plus import Fast_ACVNet_plus as stereonet
# from deepmodels.deeppruner import DeepPruner as stereonet
# from nets.aanet import AANet as stereonet
# from stereonet.stereonet import StereoNet as stereonet
# from models.coexnet.g2l import G2l as stereonet
# model =G2l()
# model=torch.jit.script(myCoEx()).cuda()
# model = HITNet_SF()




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

    # from models.coexnet.g2l import G2l as stereonet
    # from models.hitnet.hit_net_sf import HITNet_SF as stereonet
    # from models.acvnet.acv import ACVNet as stereonet
    # from deepmodels.deeppruner import DeepPruner as stereonet
    # from nets.aanet import AANet as stereonet
    # from core.igev_stereo import IGEVStereo as stereonet
    # from models.psmnet.stackhourglass import PSMNet as stereonet
    # from models.cfnet.cfnet import CFNet as stereonet
    from models.fast_acvnet.Fast_ACV_plus import Fast_ACVNet_plus as stereonet

    model = stereonet()

    model=model.cuda()
    model=model.eval()

    x1=torch.randn(1,3,480,736)
    y1=torch.randn(1,3,480,736)

    x2=torch.randn(1,3,1024,1504)
    y2=torch.randn(1,3,1024,1504)

    x3=torch.randn(1,3,384,1248)
    y3=torch.randn(1,3,384,1248)


    # x1=torch.randn(1,3,512,768)
    # y1=torch.randn(1,3,512,768)

    # x2=torch.randn(1,3,1024,1536)
    # y2=torch.randn(1,3,1024,1536)

    # x3=torch.randn(1,3,384,1280)
    # y3=torch.randn(1,3,384,1280)

    x_list = [x1,x2,x3]
    y_list = [y1,y2,y3]

    for i in range(len(x_list)):
        x = x_list[i].cuda()
        y = y_list[i].cuda()

        total = 0
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        for j in range(10):
            with torch.no_grad():  # 禁用梯度计算，节省显存
                start.record()
                result = model(x, y)
                end.record()
                torch.cuda.synchronize()
                runtime = start.elapsed_time(end)
                if j >= 5:
                    total += runtime
                print(runtime)

            torch.cuda.empty_cache()  # 清空未使用的 CUDA 显存缓存

        print("avg:{}".format(total / 5))
