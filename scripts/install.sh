#!/bin/bash

conda create --name wham_hamer python=3.10 -y
conda activate wham_hamer

pip install torch==2.4.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# if have nvcc problem, then use those 2 lines
# conda install pytorch==2.4.0 torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
# conda install -c nvidia cuda-toolkit=12.4

pip install -e .[all]
pip install flash-attn==2.7.3 --no-build-isolation
pip install -v -e third-party/ViTPose

# Install PyTorch3D (optional) for visualization
conda install -c fvcore -c iopath -c conda-forge fvcore iopath -y
pip install --no-index --no-cache-dir pytorch3d -f https://github.com/MiroPsota/torch_packages_builder/releases/download/pytorch3d-0.7.8/pytorch3d-0.7.8+pt2.4.0cu124-cp310-cp310-linux_x86_64.whl

# Install DPVO
cd third-party/DPVO
wget https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
unzip eigen-3.4.0.zip -d thirdparty && rm -rf eigen-3.4.0.zip

pip install torch-scatter -f https://data.pyg.org/whl/torch-2.4.0+cu124.html

# # ONLY IF your GCC version is larger than 10
# conda install -c conda-forge gxx=9.5

pip install .

# Install apex (optional)
cd ~
git clone https://github.com/NVIDIA/apex
cd apex
# Python-only build
pip install -v --disable-pip-version-check --no-build-isolation --no-cache-dir ./
# # Apex with CUDA and C++ extensions, but slow
# pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation --config-settings "--build-option=--cpp_ext" --config-settings "--build-option=--cuda_ext" ./