#!/usr/bin/env bash
# ============================================================
#  setup_gpu.sh — Full environment fix (Linux/macOS)
# ============================================================
set -e

echo "[1/4] Uninstalling existing torch / numpy ..."
pip uninstall torch torchvision numpy -y 2>/dev/null || true

echo "[2/4] Installing NumPy 1.x ..."
pip install "numpy>=1.24.0,<2.0.0"

echo "[3/4] Installing PyTorch 2.3.1 + CUDA 12.1 ..."
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

echo "[4/4] Installing remaining dependencies ..."
pip install "opencv-python>=4.7.0" "Pillow>=9.4.0" \
    "albumentations>=1.3.0,<2.0.0" tqdm matplotlib scipy streamlit

echo ""
echo "Verifying ..."
python -c "
import numpy as np, torch
cuda = torch.cuda.is_available()
print('NumPy   :', np.__version__)
print('PyTorch :', torch.__version__)
print('CUDA    :', cuda)
print('GPU     :', torch.cuda.get_device_name(0) if cuda else 'N/A')
"
