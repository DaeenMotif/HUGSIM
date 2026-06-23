#!/usr/bin/env bash
# HUGSIM reconstruction: train_ground.py then train.py.
# Usage: run_recon.sh <scene_dir> <model_dir> <gpu> <base_cfg_name> <ground_iters>
#   base_cfg_name: waymo_gs_base_smoke.yaml (smoke) | waymo_gs_base.yaml (full)
#   ground_iters : iteration at which train_ground saves its ckpt (600 smoke | 30000 full)
# train.py hard-loads ckpts/ground_chkpnt30000.pth, so for smoke we copy the smoke ckpt to that name.
set -u -o pipefail
SCENE=$1; MODEL=$2; GPU=$3; BASE=$4; GITERS=$5; DATACFG=${6:-custom.yaml}
export PATH="/home/daeen/.pixi/bin:$PATH"
cd /home/daeen/HUGSIM || exit 1
mkdir -p "$MODEL"

echo "==== train_ground ($BASE + $DATACFG) GPU$GPU $(date -u +%FT%TZ) ===="
CUDA_VISIBLE_DEVICES=$GPU pixi run python -u train_ground.py \
    --base_cfg ./configs/$BASE --data_cfg ./configs/$DATACFG \
    --source_path "$SCENE" --model_path "$MODEL"
gc="$MODEL/ckpts/ground_chkpnt${GITERS}.pth"
if [ "$GITERS" != "30000" ]; then
    [ -f "$gc" ] && cp -f "$gc" "$MODEL/ckpts/ground_chkpnt30000.pth" && echo "[ckpt] copied $gc -> ground_chkpnt30000.pth"
fi
[ -f "$MODEL/ckpts/ground_chkpnt30000.pth" ] || { echo "FATAL: ground_chkpnt30000.pth missing; train.py would fail"; exit 1; }

echo "==== train ($BASE + $DATACFG) GPU$GPU $(date -u +%FT%TZ) ===="
CUDA_VISIBLE_DEVICES=$GPU pixi run python -u train.py \
    --base_cfg ./configs/$BASE --data_cfg ./configs/$DATACFG \
    --source_path "$SCENE" --model_path "$MODEL"
echo "==== recon DONE $(date -u +%FT%TZ) -> $MODEL ===="