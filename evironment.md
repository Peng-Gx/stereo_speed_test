conda create -n mystereo python=3.8
conda activate mystereo

conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=11.8 -c pytorch -c nvidia
conda install ruamel.yaml
pip install opencv-python
pip install scikit-image
pip install tensorboard==2.12.0
pip install matplotlib 
pip install tqdm
pip install timm==0.6.5