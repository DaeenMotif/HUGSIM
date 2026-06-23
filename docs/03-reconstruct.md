# 03 · Reconstruct — train, export, render

Train a Gaussian-splatting scene from `datasets/000`, export it, render eval videos. All from repo root, inside the env.

## Variants we use
| Variant | base_cfg | data_cfg | What |
|---|---|---|---|
| **base** | `waymo_gs_base.yaml` | `custom.yaml` | SH-1, no semantic, no unicycle |
| **v2** | `waymo_gs_base_v2.yaml` | `custom_v2.yaml` | SH-3 + semantic loss |
| **v3** | `waymo_gs_base_v2.yaml` | `custom_v3_unicycle.yaml` | v2 + unicycle dynamic trajectories |

Models land in `models/<variant>/`, exports in `models/<variant>/exports/iterN/`, videos/plots in `viz/recon_<variant>/`.

## 1. Train (ground plane first, then full GS)
```bash
# Wrapper: run_recon.sh <scene> <model_out> <gpu> <base_cfg> <ground_iters> [data_cfg]
bash scripts/run_recon.sh datasets/000 models/000_v3 0 waymo_gs_base_v2.yaml 30000 custom_v3_unicycle.yaml
```
It runs these two steps (callable directly):
```bash
# 1) ground/road surfels
CUDA_VISIBLE_DEVICES=0 pixi run python -u train_ground.py \
    --base_cfg ./configs/waymo_gs_base_v2.yaml --data_cfg ./configs/custom_v3_unicycle.yaml \
    --source_path datasets/000 --model_path models/000_v3
# 2) full scene (static + dynamic + ground); hard-loads models/000_v3/ckpts/ground_chkpnt30000.pth
CUDA_VISIBLE_DEVICES=0 pixi run python -u train.py \
    --base_cfg ./configs/waymo_gs_base_v2.yaml --data_cfg ./configs/custom_v3_unicycle.yaml \
    --source_path datasets/000 --model_path models/000_v3
```
> Smoke-test first: `datasets/000_smoke`, `waymo_gs_base_smoke.yaml`, ground_iters `600`.
> Run long jobs detached so a disconnect can't kill them: `nohup setsid bash -c '…' </dev/null >logs/recon.log 2>&1 &`.

## 2. (Optional) auto-render checkpoints during training
```bash
# Renders each checkpoint into a 6-cam grid as it lands -> viz/recon_v3/
bash scripts/watch_and_render.sh models/000_v3 1 viz/recon_v3 7000 15000 30000
```

## 3. Export the trained scene (for render + simulator)
```bash
# ckpts/chkpnt{N}.pth -> scene.pth + dynamic_*.pth (+ unicycle_*.pth for v3) + cfg/meta/ground_param
pixi run python eval_render/export_scene.py \
    --model_path models/000_v3 --output_path models/000_v3/exports/iter30000 --iteration 30000
```

## 4. Render eval videos + loss curve
```bash
# Export + render + assemble 6-cam grid videos -> viz/recon_v3/
bash scripts/run_eval_videos.sh models/000_v3 0 viz/recon_v3 30000
# Loss curve only:
pixi run python data/custom/loss_curve.py \
    --main-log logs/recon_v3.log --ground-log logs/recon_v3.log \
    --model models/000_v3 --out viz/recon_v3/loss_curve.png
```

## 5. Helpers (in `data/custom/`)
- `fast_render.py` — render-only (≈2× faster than `eval_render/render.py`).
- `assemble_render_video.py` — stitch render pngs into a 6-cam grid video.
- `render_novel_traj.py` — render a novel ego trajectory (e.g. shifted to the left lane).
- `apply_hood_overlay.py` — composite the real ego-hood onto side-cam renders (removes hood artifacts).
- `compare_dynamic_vehicles.py`, `plot_unicycle_trajectories.py` — v2-vs-v3 dynamic-vehicle comparison + unicycle trajectory plots.

> **Note on v2 vs v3:** on this scene the boxes are already smooth, so v3 (unicycle) ≈ v2 in image quality. Keep **v3** as the canonical export — it's what the simulator's `UnicyclePlanner` needs. See **[SIMULATOR.md](SIMULATOR.md)**.

Next: **[SIMULATOR.md](SIMULATOR.md)** (closed-loop sim).
