#!/usr/bin/env bash
# Run InverseForm semantic segmentation on a HUGSIM scene for a set of cameras on one GPU.
# Usage: run_inverseform.sh <gpu> <scene_dir> <cam> [<cam> ...]
set -u
GPU=$1; SCENE=$2; shift 2; CAMS="$*"
CKPT=/home/daeen/HUGSIM/hrnet48_OCR_HMS_IF_checkpoint.pth
export PATH="/home/daeen/.pixi/bin:$PATH"
cd /home/daeen/HUGSIM || exit 1
for cam in $CAMS; do
  echo "==== InverseForm cam_${cam} on GPU ${GPU}  $(date -u +%FT%TZ) ===="
  mkdir -p "${SCENE}/semantics/cam_${cam}"
  pixi run bash -c "cd data/InverseForm && CUDA_VISIBLE_DEVICES=${GPU} \
    torchrun --nproc_per_node=1 --master_port=$((29500 + GPU)) validation.py \
    --input_dir ${SCENE}/images/cam_${cam} \
    --output_dir ${SCENE}/semantics/cam_${cam} \
    --model_path ${CKPT} \
    --arch ocrnet.HRNet_Mscale --hrnet_base 48 --has_edge True"
  echo "  cam_${cam} count: $(ls ${SCENE}/semantics/cam_${cam}/*.npy 2>/dev/null | wc -l) npy"
done
echo "==== DONE GPU ${GPU} cams ${CAMS}  $(date -u +%FT%TZ) ===="
