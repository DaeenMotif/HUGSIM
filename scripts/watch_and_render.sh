#!/usr/bin/env bash
# Incrementally render checkpoints into GT|render videos AS THEY LAND during training
# (robust to crashes/disconnects: each checkpoint's video is produced the moment it's complete).
# Usage: watch_and_render.sh <model_dir> <gpu> <viz_dir> <iter> [<iter> ...]
# Env: LOG=<train log>  SKIP_TRAIN=1 (test-only, faster)  EXPORT_BASE=<dir>
set -u
MODEL=$1; GPU=$2; VIZ=$3; shift 3; ITERS="$*"
LOG=${LOG:-/home/daeen/HUGSIM/logs/recon_retrain.log}
# exports now nest under the model dir: models/<variant>/exports/iterN
RENDER_FLAGS=""; [ "${SKIP_TRAIN:-0}" = "1" ] && RENDER_FLAGS="--skip_train"
export PATH="/home/daeen/.pixi/bin:$PATH"
cd /home/daeen/HUGSIM || exit 1
mkdir -p "$VIZ"
ck="$MODEL/ckpts"
MNAME=$(basename "$MODEL")

for N in $ITERS; do
  echo "[watch] waiting for chkpnt${N}.pth ... $(date -u +%FT%TZ)"
  while [ ! -f "$ck/chkpnt${N}.pth" ]; do sleep 30; done
  # ensure fully written: size stable for one interval
  prev=-1
  while :; do cur=$(stat -c%s "$ck/chkpnt${N}.pth" 2>/dev/null || echo 0)
    [ "$cur" != "0" ] && [ "$cur" = "$prev" ] && break; prev=$cur; sleep 20; done
  echo "[watch] rendering iter $N $(date -u +%FT%TZ)"
  EXP="$MODEL/exports/iter${N}"
  pixi run python -u eval_render/export_scene.py --model_path "$MODEL" --output_path "$EXP" --iteration "$N"
  CUDA_VISIBLE_DEVICES=$GPU pixi run python -u data/custom/fast_render.py --model_path "$EXP" --iteration "$N" $RENDER_FLAGS
  pixi run python -u data/custom/assemble_render_video.py --model "$EXP" --iter "$N" --viz "$VIZ" --cams 1 2 3 4 5 6
  echo "[watch] iter $N video done -> $VIZ  $(date -u +%FT%TZ)"
done
echo "[watch] loss curve ..."
pixi run python -u data/custom/loss_curve.py --main-log "$LOG" --ground-log "$LOG" --model "$MODEL" --out "$VIZ/loss_curve.png"
echo "[watch] ALL DONE $(date -u +%FT%TZ)"
