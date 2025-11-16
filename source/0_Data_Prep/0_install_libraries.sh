#!/bin/bash

echo "================ Setting up environment ================"

# --------------------------------------------------------
# 0. Basic system update
# --------------------------------------------------------
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-pip python3-venv unzip

# Optional: Create a venv so everything stays clean
python3 -m venv env
source env/bin/activate

echo "Python version:"
python3 --version

echo "================ Installing core DL libraries ================"


# --------------------------------------------------------
# 0. Stable versions of numpy & opencv
# --------------------------------------------------------
pip install numpy==1.26.4
pip install opencv-python==4.9.0.80
pip install scikit-learn
pip isntall pandas
pip install seaborn

# --------------------------------------------------------
# 1. Install PyTorch (Stable + GPU)
#    Torch 2.2.2 + CUDA 11.8 → 最稳定组合
# --------------------------------------------------------
pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 torchaudio==2.2.2 --extra-index-url https://download.pytorch.org/whl/cu118

echo "Torch installed:"
python3 - <<EOF
import torch
print('Torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
EOF

# --------------------------------------------------------
# 2. YOLO (官方 ultralytics stable)
# --------------------------------------------------------
pip install ultralytics

# --------------------------------------------------------
# 3. Coco evaluation tools
# --------------------------------------------------------
pip install pycocotools
pip install faster-coco-eval

# --------------------------------------------------------
# 4. EfficientDet + TIMM (EfficientNet backbone dependency)
# --------------------------------------------------------
pip install timm==0.9.16
pip install effdet==0.4.1

# --------------------------------------------------------
# 5. Metrics tools
# --------------------------------------------------------
pip install torchmetrics
pip install torchmetrics[detection]

# --------------------------------------------------------
# 6. Kaggle dataset download (optional)
# --------------------------------------------------------
pip install kagglehub


echo "================ All libraries installed successfully! ================"
echo "To activate venv later: source env/bin/activate"
