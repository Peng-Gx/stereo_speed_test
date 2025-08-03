import os
import random

def get_split(filepath, valpath, trainpath):
    with open(filepath) as f:
        lines = [line.rstrip() for line in f.readlines()]
    random.shuffle(lines)
    splitnum = int(len(lines)*0.1)
    vallist = lines[:splitnum]
    vallist.sort()
    trainlist = lines[splitnum:]
    trainlist.sort()

    with open(valpath, 'w') as f:
        for i in vallist:
            f.write(i+'\n')
    with open(trainpath, 'w') as f:
        for i in trainlist:
            f.write(i+'\n')
    


if __name__=='__main__':
    filepath = './filenames/kitti12_train_all.txt'
    valpath = './filenames/new_kitti12_val.txt'
    trainpath = './filenames/new_kitti12_train.txt'
    get_split(filepath, valpath, trainpath)

    kitti15trainpath = './filenames/kitti15_train.txt'
    kitti12_15trainpath = './filenames/new_kitti12_15_train.txt'

    total = []
    with open(trainpath) as f:
        lines = [line.rstrip() for line in f.readlines()]
        total+=lines

    with open(kitti15trainpath) as f:
        lines = [line.rstrip() for line in f.readlines()]
        total+=lines

    with open(kitti12_15trainpath, 'w') as f:
        for i in total:
            f.write(i+'\n')

    