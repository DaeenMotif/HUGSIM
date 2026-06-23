#!/usr/bin/env bash
# Post-training: for each validation checkpoint, EXPORT (ckpts/chkpnt{N} -> scene.pth) then RENDER
# (render.py needs the exported scene.pth layout), then build GT-vs-render trajectory videos + loss curve.
# Usage: run_eval_videos.sh <model_dir> <gpu> [viz_dir] [iters...]
# Env: LOG=<train log>  SKIP_TRAIN=1 (render test views only, faster/choppier)
set -u -o pipefail
MODEL=$1; GPU=$2; VIZ=${3:-/home/daeen/HUGSIM/viz/recon_base}
shift $(( $# >= 3 ? 3 : 2 )); ITERS="${*:-7000 15000 30000}"
LOG=${LOG:-/home/daeen/HUGSIM/logs/recon_full.log}
# exports now nest under the model dir: models/<variant>/exports/iterN
RENDER_FLAGS=""; [ "${SKIP_TRAIN:-0}" = "1" ] && RENDER_FLAGS="--skip_train"
export PATH="/home/daeen/.pixi/bin:$PATH"
cd /home/daeen/HUGSIM || exit 1
mkdir -p "$VIZ"
MNAME=$(basename "$MODEL")

for N in $ITERS; do
  if [ ! -f "$MODEL/ckpts/chkpnt${N}.pth" ]; then echo "[skip] no chkpnt${N}.pth"; continue; fi
  EXP="$MODEL/exports/iter${N}"
  echo "==== export iter $N -> $EXP  $(date -u +%FT%TZ) ===="
  pixi run python -u eval_render/export_scene.py --model_path "$MODEL" --output_path "$EXP" --iteration "$N"
  echo "==== render.py iter $N (GPU $GPU) $RENDER_FLAGS ===="
  CUDA_VISIBLE_DEVICES=$GPU pixi run python -u eval_render/render.py --model_path "$EXP" --iteration "$N" $RENDER_FLAGS
  echo "==== assemble videos iter $N ===="
  pixi run python -u data/custom/assemble_render_video.py --model "$EXP" --iter "$N" --viz "$VIZ" --cams 1 2 3 4 5 6
done

echo "==== loss curve ===="
pixi run python -u data/custom/loss_curve.py --main-log "$LOG" --ground-log "$LOG" --model "$MODEL" --out "$VIZ/loss_curve.png"
echo "==== eval videos + loss curve DONE -> $VIZ  $(date -u +%FT%TZ) ===="
