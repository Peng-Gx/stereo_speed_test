#!/bin/bash
#SBATCH --job-name=my_stereo_train                # 作业名
#SBATCH --partition=gpuA800 
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8       # 1:8 的 GPU:CPU 配比
#SBATCH --gres=gpu:1              # 1 块 GPU          
#SBATCH --output=./out/%j.out
#SBATCH --error=./out/%j.err

#SBATCH --time=1440


hostname
nvidia-smi
source activate mystereo

# python main_coex.py --datapath ../SceneFlow --batch_size 8 --lr 0.001 --epochs 20 --lrepochs 15:10


python main_mycoex.py --datapath ../sub_sceneflow --cos_section 30,40 --epochs 50 --lrepochs 25,40:3\
    --patience 4 --factor 0.5\
    --batch_size 4 --test_batch_size 4 --num_workers 8  --lr 0.001 --min_lr 0.0001 --save_freq 5\
    --only_disp4  --loadckpt log/2024-06-15_00-09-49/checkpoint_000014.ckpt
    # --logdir log/2024-06-14_17-16-29 --resume


# python main_mycoex.py --datapath ../SceneFlow --epochs 35 --cos_section 17,26 --lrepochs 22,31:3\
#     --batch_size 8 --test_batch_size 4 --num_workers 8  --lr 0.001 --min_lr 0.0001 --save_freq 1\
#     --whole_with_ckpt --loadckpt log/2024-07-06_12-32-19/checkpoint_000004.ckpt
#     --logdir log/2024-06-30_23-08-27 --resume


#resume
# python main_mycoex.py --datapath ../SceneFlow --cos_section 19,23 --epochs 25 \
#     --logdir ./log/2024-05-18_15-10-20 --resume\
#     --batch_size 8 --test_batch_size 4 --num_workers 8  --lr 0.0001 --min_lr 0.00001 --save_freq 1

