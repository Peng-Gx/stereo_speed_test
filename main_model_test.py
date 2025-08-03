# from __future__ import print_function, division
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
from torch.autograd import Variable
import torchvision.utils as vutils
import torch.nn.functional as F
import numpy as np
import time
# from tensorboardX import SummaryWriter
from datasets import __datasets__
# from models import __models__, model_loss_train_attn_only, model_loss_train_freeze_attn, model_loss_train, model_loss_test
from utils import *
from torch.utils.data import DataLoader
import gc
# from apex import amp
# import cv2
# from datasets import sceneflow_listfile

from models.coexnet.myCoEx import myCoEx
from models.coexnet.CoEx import CoEx
# from tqdm import tqdm

import torch
import torch.nn.functional as F
import shutil


def generate_random_mask(target, density=0.01):
    b,c,h,w = target.shape
    
    mask = torch.zeros(target.shape, dtype=torch.bool, device=target.device)

    n = int(h*w*density)

    # 随机生成 3x3 方格的起始位置
    random_h = torch.randint(0, h-3, (b, n))  # 随机选择行起始位置，保证不超出边界
    random_w = torch.randint(0, w-3, (b, n))  # 随机选择列起始位置，保证不超出边界

    # 在随机位置填充 3x3 的掩码区域
    for i in range(b):
        mask[i,:, random_h[i].unsqueeze(1) + torch.tensor([0,0,0,0]).unsqueeze(0), random_w[i].unsqueeze(1) + torch.arange(4).unsqueeze(0)] = True
        mask[i,:, random_h[i].unsqueeze(1) + torch.tensor([1,1,1,1]).unsqueeze(0), random_w[i].unsqueeze(1) + torch.arange(4).unsqueeze(0)] = True
        mask[i,:, random_h[i].unsqueeze(1) + torch.tensor([2,2,2,2]).unsqueeze(0), random_w[i].unsqueeze(1) + torch.arange(4).unsqueeze(0)] = True
        mask[i,:, random_h[i].unsqueeze(1) + torch.tensor([3,3,3,3]).unsqueeze(0), random_w[i].unsqueeze(1) + torch.arange(4).unsqueeze(0)] = True 
    return mask 

if __name__ == '__main__':
    left = torch.randn(1,3,256,512)
    right = torch.randn(1,3,256,512)
    # left.cuda()
    # right.cuda()

    # from models.es3nets.realtimestereo import RTStereoNet
    # from models.g2l.g2l import G2l as StereoNet
    # from models.coexnet.CoEx import CoEx as StereoNet
    from models.cfnet.cfnet import CFNet as StereoNet

    # model = myCoEx()
    # model = RTStereoNet(maxdisp=192, multi_scale=False)
    model = StereoNet(256)
    model = nn.DataParallel(model)
    model.cuda()
    model.eval()

    # pre_state_dict = torch.load("pretrained_model/cfnet_sceneflow_pretraining.ckpt")
    # model.load_state_dict(pre_state_dict['model'])

    result = model(left, right)
    for out in result:
        for outout in out:
            print(outout.shape)

    # mask = generate_random_mask(left)
    # print(mask)
    # print(mask.float().mean())