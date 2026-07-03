@echo off
REM ============================================================
REM  setup_gpu.bat  —  Full environment fix for GPU + NumPy
REM
REM  FROM CMD:         setup_gpu.bat
REM  FROM POWERSHELL:  .\setup_gpu.bat
REM
REM  Fixes:
REM    1. Installs PyTorch 2.3.1 + CUDA 12.1 (GPU support)
REM    2. Downgrades NumPy to <2.0 (fixes "Numpy is not available" crash)
REM    3. Pins albumentations <2.0 (fixes A.Affine API compatibility)
REM ============================================================

echo.
echo [1/4] Uninstalling existing torch / torchvision / numpy ...
pip uninstall torch torchvision torchaudio numpy -y 2>nul

echo.
echo [2/4] Installing NumPy 1.x (required by torch 2.3 C-extensions) ...
pip install "numpy>=1.24.0,<2.0.0"

echo.
echo [3/4] Installing PyTorch 2.3.1 + CUDA 12.1 ...
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 --index-url https://download.pytorch.org/whl/cu121

echo.
echo [4/4] Installing remaining dependencies ...
pip install "opencv-python>=4.7.0" "Pillow>=9.4.0" "albumentations>=1.3.0,<2.0.0" tqdm matplotlib scipy streamlit

echo.
echo ============================================================
echo  Verifying installation ...
echo ============================================================
python -c "import numpy as np; import torch; cuda=torch.cuda.is_available(); print('NumPy   :', np.__version__); print('PyTorch :', torch.__version__); print('CUDA    :', cuda); print('GPU     :', torch.cuda.get_device_name(0) if cuda else 'N/A')"

echo.
echo ============================================================
echo  If CUDA = True above, start training with:
echo    python train.py --data dataset/TUSimple/train_set --epochs 30 --batch 8
echo ============================================================
pause
