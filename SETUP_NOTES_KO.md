# ACE-Step 1.5 — 이 PC 세팅 노트

## 이 PC 환경
- GPU: **AMD Radeon RX 6700S (8GB VRAM)** — NVIDIA 없음 → CUDA 사용 불가
- RAM: 15.2GB
- 공식 Python: 3.13(시스템) + **3.12(이번에 설치, ACE-Step 필수)**

## 현재 동작 구성 (CPU 모드, base)
- DiT: `acestep-v15-turbo` (2B, int8 양자화)
- LM: CPU 티어라 자동 비활성(DiT-only)
- 모델 가중치: `checkpoints/` (약 9.4GB, HuggingFace에서 다운로드 완료)

## 실행 방법
```
start_cpu.bat
```
→ 브라우저에서 http://127.0.0.1:7860

## ⚠️ 겪은 함정과 해결 (중요)
**증상:** `uv sync` 후 `uv run acestep` 실행 시 `OPENSSL_Uplink(...): no OPENSSL_Applink`
네이티브 abort로 즉시 죽음 (gradio import 중 SSL 컨텍스트 생성 시점).

**원인:** uv가 받는 standalone CPython(python-build-standalone)의 `python.exe`는
`OPENSSL_Applink` 심볼을 제공하지 않음. 그래서 번들 libcrypto가 BIO 파일 함수를
호출하는 `ssl.create_default_context()`에서 abort. 공식 python.org 빌드는 applink 제공.

**해결:** 공식 python.org **3.12**로 venv를 재생성.
```
winget install --id Python.Python.3.12 -e --scope user
set UV_PYTHON_PREFERENCE=only-system
uv venv --python "C:\Users\woomin\AppData\Local\Programs\Python\Python312\python.exe"
uv sync --python "C:\Users\woomin\AppData\Local\Programs\Python\Python312\python.exe"
```
→ `.venv\Scripts\python.exe -c "import ssl; ssl.create_default_context()"` 정상 확인.
**그래서 `uv run` 대신 `.venv\Scripts\acestep.exe`를 직접 호출함.**

## ✅ GPU 가속 (작동함!) — 네이티브 ROCm PyTorch (ZLUDA 아님)

**RX 6700S(RDNA2/실제 gfx1032)에서 GPU 생성 성공.** 20초 곡 생성 검증 완료.

### 실행
```
start_gpu_rocm.bat
```
→ http://127.0.0.1:7860  (GPU: AMD Radeon RX 6700S)

### 핵심 레시피 (`venv_rocm`)
1. 공식 python.org **3.12**로 venv 생성, ACE-Step 의존성 설치(uv sync).
2. cu torch 제거 후 **TheRock 네이티브 ROCm torch** 설치 (TheRock = AMD 빌드 시스템, gfx103x 네이티브 지원):
   ```
   uv pip install --python venv_rocm\Scripts\python.exe ^
     --index-url https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/ ^
     --prerelease allow torch torchvision torchaudio
   ```
   → torch 2.13.0a0+rocm7.13, `torch.version.hip` 잡힘. 휠이 gfx103x rocBLAS 동봉(HIP SDK/ZLUDA 불필요).
3. **torchao 제거** (ROCm Windows torch엔 `torch._C._distributed_c10d` 없어 import 실패):
   `uv pip uninstall --python venv_rocm\Scripts\python.exe torchao`
4. `vector_quantize_pytorch/lookup_free_quantization.py`의 `from torch.distributed import nn` 을 try/except로 가드(추론엔 불필요).
5. 환경변수: `TORCH_BLAS_PREFER_HIPBLASLT=0`(hipBLASLt는 RDNA2 미지원 → rocBLAS 폴백), `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `MIOPEN_FIND_MODE=FAST`, `ACESTEP_LM_BACKEND=pt`.
6. 실행 인자: `--device cuda --backend pt --offload_to_cpu true --quantization none`
   (8GB라 양자화 없이 offload + 타일드 VAE 디코드로 맞춤. flash_attn/nano-vllm/triton 없음 → SDPA/pt 폴백 자동.)

### 왜 ZLUDA가 아니라 ROCm인가
- ZLUDA + torch 2.7(cu)는 `cublasLtMatmul`을 강제 import하는데, RDNA2용 cuBLASLt(=hipBLASLt)가 없어 막힘.
- TheRock 네이티브 ROCm torch는 hipBLASLt를 끄고(`TORCH_BLAS_PREFER_HIPBLASLT=0`) rocBLAS(gfx1031/1032 지원)로 동작 → 통과.

### ⚠️ 안정성 (RDNA2 ROCm는 비공식)
- **5Hz LM(0.6B)의 rocBLAS 연산이 간헐적으로 `hipErrorLaunchFailure`를 내고 GPU 컨텍스트를 망가뜨림** → 이후 기본 할당도 크래시. 복구는 **재부팅**.
- 그래서 안정 모드 런처 제공: **`start_gpu_rocm_stable.bat`** (= `--init_llm false`, DiT-only).
  LM을 안 써서 그 크래시 경로를 피함. 프롬프트 반영력은 약간 낮지만 안정적.
- `start_gpu_rocm.bat` = LM 포함(품질↑, 가끔 크래시 가능). 크래시 나면 재부팅 후 stable 사용.

### 런처 정리
- `start_gpu_rocm_stable.bat` — GPU, DiT-only (권장: 안정)
- `start_gpu_rocm.bat` — GPU, LM 포함 (품질, 불안정 가능)
- `start_cpu.bat` — CPU (가장 안정, 느림)

### 참고
- 8GB VRAM이라 base(2B turbo)까지. XL(4B)은 불가.
- 첫 생성은 MIOpen 커널 튜닝으로 느림(20초 곡 ~3분). 이후 빨라짐.
