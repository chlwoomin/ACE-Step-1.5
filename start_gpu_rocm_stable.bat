@echo off
REM ACE-Step 1.5 - AMD GPU (ROCm), STABLE mode = DiT-only (5Hz LM disabled).
REM The 0.6B LM's rocBLAS GEMMs can intermittently hit hipErrorLaunchFailure
REM on unofficial RDNA2 ROCm and wedge the GPU (requires reboot). Disabling the
REM LM avoids that path. Slightly lower prompt-adherence, but reliable.
cd /d "%~dp0"
set TORCH_BLAS_PREFER_HIPBLASLT=0
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set MIOPEN_FIND_MODE=FAST
set TOKENIZERS_PARALLELISM=false
set PYTHONUNBUFFERED=1
set PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
venv_rocm\Scripts\acestep.exe ^
  --port 7860 ^
  --server-name 127.0.0.1 ^
  --language en ^
  --config_path acestep-v15-turbo ^
  --device cuda ^
  --init_llm false ^
  --offload_to_cpu true ^
  --quantization none ^
  --init_service true
pause
