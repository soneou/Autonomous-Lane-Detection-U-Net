# ============================================================
#  check_gpu.ps1  —  Verify environment and start training
#  Run from PowerShell: .\check_gpu.ps1
# ============================================================

Write-Host ""
Write-Host "=== Environment Check ===" -ForegroundColor Cyan

$output = python -c @"
import sys
try:
    import numpy as np
    np_ver = np.__version__
    np_ok = tuple(int(x) for x in np_ver.split('.')[:2]) < (2, 0)
except Exception as e:
    np_ver = f'ERROR: {e}'
    np_ok = False

try:
    import torch
    pt_ver = torch.__version__
    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda else 'N/A'
except Exception as e:
    pt_ver = f'ERROR: {e}'
    cuda = False
    gpu = 'N/A'

print(f'NumPy   : {np_ver}  ({"OK - 1.x" if np_ok else "BAD - must be <2.0, run setup_gpu.bat"})')
print(f'PyTorch : {pt_ver}')
print(f'CUDA    : {cuda}')
print(f'GPU     : {gpu}')
print(f'STATUS  : {"READY" if (cuda and np_ok) else "NEEDS FIX - run .\\setup_gpu.bat"}')
"@

Write-Host $output

if ($output -match "STATUS  : READY") {
    Write-Host ""
    Write-Host "GPU is ready! Starting training..." -ForegroundColor Green
    Write-Host ""
    python train.py --data dataset/TUSimple/train_set --epochs 30 --batch 8
} else {
    Write-Host ""
    Write-Host "Environment needs fixing. Run: .\setup_gpu.bat" -ForegroundColor Yellow
}
