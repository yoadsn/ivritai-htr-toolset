@echo off
setlocal
cd /d "%~dp0.."
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set PYTHONUTF8=1
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import torch,ink_sep.train; assert torch.version.hip and torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit /b 1
"%PY%" -u -m orli_ft.train --device cuda --precision bf16 ^
 --pretrained dist/orli-v2-cutout --enable-ink-mask --freeze-encoder --grad-checkpoint ^
 --lr 5e-6 --mask-lr-mult 1 --reg-lr-mult 1.5 --warmup-steps 30 ^
 --steps 1000 --batch-size 1 --grad-accum 4 --num-workers 2 ^
 --layout-ratio 0.35 --eval-every 100 --seed 379 %*
