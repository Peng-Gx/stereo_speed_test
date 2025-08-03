from models.coexnet.myCoEx import myCoEx
from models.coexnet.CoEx import CoEx
from models.acvnet.acv import ACVNet
import torch

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.coexnet.submodules.Submodule import SubModule


x=torch.randn(1,3,256,512)
y=torch.randn(1,3,256,512)
model=myCoEx()
# model=ACVNet(192,False,True)

result=model(x,y)[0]
print(result.shape)

# from __future__ import print_function, division

# import numpy as np
# import cv2

# def disp_to_color(img):
#     b,c,h,w = img.shape

#     mapMatrix = np.array([[0,0,0,114],[0,0,1,185],[1,0,0,114],[1,0,1,174],
#                             [0,1,0,114],[0,1,1,185],[1,1,0,114],[1,1,1,0]])
#     bins = mapMatrix[:-1,-1]
#     cbins = np.cumsum(bins)
#     bins = bins/cbins[-1]
#     cbins = cbins[:-1]/cbins[-1]

#     cbins_ = np.repeat(np.repeat(np.repeat(cbins.reshape(1,-1,1,1), b, axis=0), h, axis=2), w, axis=3)
#     img_ = np.repeat(img, len(cbins), axis=1)
#     ind = np.sum(img_>cbins_, axis=1, keepdims=True)
#     print(ind.shape)
#     print(ind)
#     cbins = np.insert(cbins, 0, 0.)
#     bins = 1/bins

#     img_left = (img-cbins[ind])*bins[ind]
#     img_left = np.repeat(img_left, 3, axis=1)
#     print(img_left)
#     img_right = 1-img_left
#     print(img_right)
#     color_left = np.concatenate((mapMatrix[ind, 2], mapMatrix[ind, 1], mapMatrix[ind, 0]), axis=1)
#     color_right = np.concatenate((mapMatrix[ind+1, 2], mapMatrix[ind+1, 1], mapMatrix[ind+1, 0]), axis=1)
#     color_img = color_left*img_right+color_right*img_left
#     return color_img

# img = np.random.rand(1,1,12,24)
# img = disp_to_color(img)*255
# img = img.transpose(0,2,3,1)
# print(img.shape)
# cv2.imwrite('test.png', img[0])

# import torch

# def create_positional_encoding(pos, dmodel):
#     pe = []
#     for i in range(dmodel):
#         temp = torch.exp((-2*i/dmodel)*torch.log(torch.tensor(1000.))).reshape(1,1).repeat(pos.shape[0],1)
#         if i%2==0:
#             pe.append(torch.sin(pos*temp))
#         else:
#             pe.append(torch.cos(pos*temp))
#     pe = torch.cat(pe, dim=1)
#     return pe

# # 假设我们要为序列中的位置0创建一个位置编码向量
# pos = torch.tensor([[1],[2]])
# dmodel = 4  # 嵌入向量的总维度

# # 创建位置编码向量
# positional_encoding = create_positional_encoding(pos, dmodel)

# # 输出位置编码向量的形状
# print(positional_encoding)

