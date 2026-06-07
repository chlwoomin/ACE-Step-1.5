@echo off
REM ACE-Step 1.5 - CPU launch (AMD RX 6700S has no CUDA; runs on CPU)
REM Uses the official python.org 3.12 venv directly (NOT `uv run`),
REM because uv's managed standalone Python crashes with
REM "no OPENSSL_Applink" when gradio/httpx build an SSL context.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set TOKENIZERS_PARALLELISM=false
.venv\Scripts\acestep.exe ^
  --port 7860 ^
  --server-name 127.0.0.1 ^
  --language en ^
  --config_path acestep-v15-turbo ^
  --device cpu ^
  --init_service true
pause
