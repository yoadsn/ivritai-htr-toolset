@echo off
setlocal
cd /d "%~dp0.."
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set PYTHONUTF8=1
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import torch,ink_sep.train; assert torch.version.hip and torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit /b 1
"%PY%" -u -m orli_ft.train --device cuda --precision bf16 ^
 --pretrained orli_ft/pretrained/orli_base.safetensors ^
 --encoder-input-mode rlum9ch --encoder-freeze deep ^
 --encoder-lr-mult 0.25 --stem-extra-lr-mult 3.0 ^
 --enable-ink-mask --detach-mask-neck ^
 --mask-loss-weight 0.5 --mask-loss-warmup-steps 50 --mask-lr-mult 10.0 ^
 --grad-checkpoint --image-size 1920x1440 ^
 --lr 3e-5 --reg-lr-mult 2.5 --warmup-steps 50 ^
 --steps 1000 --batch-size 1 --grad-accum 4 --num-workers 2 ^
 --layout-ratio 0.20 --layout-probe orli_ft/probes/w_n3.jpeg ^
 --eval-every 100 --seed 401 %*
