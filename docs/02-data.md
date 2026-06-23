# 02 · Data — convert our scene to HUGSIM format

Convert our preprocessed driving scene (DriveStudio-Waymo layout) into the format the HUGSIM recon code reads.

- **Source** (read-only, never modified): `/home/daeen/lidar_annotation/outputs/drivestudio_scene/000`
- **Output**: `datasets/000` (use `datasets/000_smoke` for a quick subset test)

All commands run from the repo root, inside the env (`pixi run …`).

## 1. Convert images, poses, intrinsics, LiDAR, boxes, masks
```bash
# Reads the source scene, writes the HUGSIM layout: images/, meta_data.json, lidar, masks, semantics dirs.
# Add --frames "0-30" for a fast smoke subset; omit for the full 250-frame scene.
pixi run python data/custom/convert_drivestudio_to_hugsim.py \
    --src /home/daeen/lidar_annotation/outputs/drivestudio_scene/000 \
    --out datasets/000
```

## 2. Per-vehicle dynamic point clouds (dynamic-Gaussian init)
```bash
# Accumulates in-box LiDAR per moving vehicle into the object frame -> datasets/000/dynamic_points/dynamic_<id>.ply
pixi run python data/custom/make_dynamic_points.py \
    --src /home/daeen/lidar_annotation/outputs/drivestudio_scene/000 \
    --out datasets/000 --max-pts 12000
```

## 3. Sky / road semantics (required: train_ground uses gt_semantic<=1 for road)
```bash
# Option A (preferred) — 2D semantic segmentation via InverseForm, per camera, on one GPU:
bash scripts/run_inverseform.sh 0 datasets/000 1 2 3 4 5 6
# Option B — LiDAR-ground fallback (no network needed):
pixi run python data/custom/make_semantics.py \
    --src /home/daeen/lidar_annotation/outputs/drivestudio_scene/000 --out datasets/000
```

## 4. Visual checkpoint #1 — verify the conversion (do NOT skip)
```bash
# Reproject LiDAR + 3D boxes onto images, overlay ego/sky masks -> viz/format/
pixi run python data/custom/qc_overlay.py --out datasets/000 --viz viz/format
# Short 6-cam QC video of the same -> viz/format/
pixi run python data/custom/qc_video.py --out datasets/000 --viz viz/format
```
Open `viz/format/` and confirm LiDAR/boxes land on the right pixels **before** training — misalignment here is a frame/axis bug to fix now.

## Conventions the converter bakes in (verified)
- Camera extrinsics are **already OpenCV** (cam→ego): `c2w = ego_pose @ extrinsics`. World origin = front camera of frame 0.
- LiDAR xyz from source columns 3:6 (rear-axle ego frame); flow + ground columns preserved.
- 3D boxes: order `l,w,h`, **center** origin; instances moving > 1 m are flagged **dynamic**.
- `meta_data.json` stores **relative** `images/cam_X/…` paths — so `datasets/` relocates safely.

Next: **[03-reconstruct.md](03-reconstruct.md)**.
