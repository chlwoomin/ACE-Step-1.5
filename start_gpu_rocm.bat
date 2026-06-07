@echo off
REM ACE-Step 1.5 - AMD GPU via NATIVE ROCm PyTorch (RX 6700S / gfx103x)
REM Uses TheRock's native ROCm torch in venv_rocm (NO ZLUDA).
cd /d "%~dp0"
set TORCH_BLAS_PREFER_HIPBLASLT=0
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set MIOPEN_FIND_MODE=FAST
set ACESTEP_LM_BACKEND=pt
set TOKENIZERS_PARALLELISM=false
set PYTHONUNBUFFERED=1
set PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
venv_rocm\Scripts\acestep.exe ^
  --port 7860 ^
  --server-name 127.0.0.1 ^
  --language en ^
  --config_path acestep-v15-turbo ^
  --lm_model_path acestep-5Hz-lm-0.6B ^
  --backend pt ^
  --device cuda ^
  --offload_to_cpu true ^
  --quantization none ^
  --init_service true
pause

