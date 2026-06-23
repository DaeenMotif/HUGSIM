# HUGSIM project — overview

Bridging our **proprietary, Waymo-format** driving scene into the **HUGSIM** pipeline to:
1. reconstruct a Gaussian-splatting scene, 2. render & verify quality, 3. run it in HUGSIM's **closed-loop simulator** for end-to-end AD-policy testing. Format-bridging + visual validation, not model research.

## Layout (everything lives under `/home/daeen/HUGSIM`)
```
HUGSIM/
  setup_env.sh  comment_toml.py     env install (one shot)
  docs/    SETUP · 02-data · 03-reconstruct · SIMULATOR · OVERVIEW · reference/
  scripts/ run_recon · run_eval_videos · watch_and_render · run_inverseform
  data/custom/                       our converter + render/QC tools
  configs/ waymo.yaml · custom{,_v2,_v3_unicycle}.yaml · sim/*
  datasets/   000, 000_smoke                          [gitignored]
  models/     000_base|000_v2|000_v3/  (+ exports/iter{15000,30000})  [gitignored]
  viz/        format · recon_{base,v2,v3} · render_base · sim · compare  [gitignored]
  logs/                              [gitignored]
  (+ upstream HUGSIM code; .pixi env — gitignored)
```

## Quickstart
1. **[docs/SETUP.md](SETUP.md)** — build the pixi env (CUDA-11.8 toolchain).
2. **[docs/02-data.md](02-data.md)** — convert our scene → `datasets/000`.
3. **[docs/03-reconstruct.md](03-reconstruct.md)** — train → export → render videos.
4. **[docs/SIMULATOR.md](SIMULATOR.md)** — closed-loop sim (what it does + blockers).

## Environment
`torch 2.4.1+cu118` on 4× A100. System CUDA 13 / gcc 13 are incompatible with cu118 → fixed by conda **CUDA 11.8** + **gcc-11**, `nvcc -ccbin gcc-11`, arch `sm_80`. gsplat / simple_knn / tinycudann / pytorch3d compiled. Env at `.pixi/envs/default`.

## Data conventions (verified)
- **Cameras:** extrinsics already OpenCV cam→ego ⇒ `c2w = ego_pose @ extrinsics`; poses normalized by `inv(front-cam frame-0)`. Pinhole 4×4 intrinsics, distortion 0; non-uniform sizes supported.
- **LiDAR Nx14:** xyz = cols 3:6 (ego), flow_class col9, ground col10.
- **Dynamics:** vehicles only; per-frame box RT; moving (>1 m) → dynamic Gaussians.
- **Masks:** `keep = (dynamic_vehicle==0) & (ego==0)`. **Semantics:** InverseForm hrnet48; road/sidewalk(≤1) drives the ground model.

## Variants
`base` = SH-1, no semantic/unicycle · `v2` = SH-3 + semantic · `v3` = v2 + unicycle (canonical for sim). Reconstruction quality v2≈v3; keep **v3** for the simulator.

## What's inside a model dir (`models/<variant>/`)
- `ckpts/` — **raw per-iteration training checkpoints** (resumable training state): `chkpnt{7000..30000}.pth` (static+ground), `ground_chkpnt30000.pth`, `dynamic_<id>_chkpnt{N}.pth` (per-vehicle), `unicycle_<id>.pth`. Large (~3.5G); not needed for inference.
- `exports/iter{15000,30000}/` — **minimized inference scene** that `render.py` / `closed_loop.py` actually load: `scene.pth` (static+ground merged) + `dynamic_<id>.pth` + `unicycle_<id>.pth` + `cfg.yaml`/`meta_data.json`/`ground_param.pkl`, plus the rendered `train/`+`test/` PNGs. Produced by `eval_render/export_scene.py`.
- `save_train/`, `save_test/` — validation render PNGs saved *during* training (visual monitoring only).
- `point_cloud_vis/` — point-cloud snapshots per iteration · `unicycle/` — per-vehicle trajectory viz · `results.json` — test PSNR per checkpoint.

## Masks
- **`datasets/<scene>/masks/cam_<c>/<frame>.npy`** — bool **keep-mask** per camera per frame (`True`=keep, `False`=ignore = `(dynamic_vehicle) OR (ego_hood)`). Currently **unused in training** (`ignore_dynamic: False`).
- **`datasets/<scene>/ego_masks/cam_<c>.png`** — the **static ego-hood mask, separated out** (nonzero=hood). cam_1/cam_6 (front/rear) are empty; side cams 2–5 carry the hood (~3–11%). This is the *only* mask the **render-time hood overlay** (`apply_hood_overlay.py`) needs — it's dataset-local so renders are self-contained.

## Losses (what `train.py` / `train_ground.py` actually optimize)
**Used:**
- **RGB** — L1 + SSIM: `(1-λ)·L1 + λ·SSIM`, `λ_dssim=0.2`. [all variants]
- **Semantic** — cross-entropy ×0.01 on the rendered feature map. [v2/v3, when `cfg.semantic`]
- **Ground `distort_3d`** — flatness regularizer on the ground/road surfels. [`train_ground` + `train`]
- **Unicycle reg** — `1e-3·reg + 1e-4·pos` per-vehicle kinematic trajectory. [v3, `uc_opt_pos`]

**Loaded every step but NOT used (no loss term wired):**
- **`gt_depth`** — unpacked + moved to GPU but never supervised ⇒ **no depth/geometry loss**, even though LiDAR depth is available. Leaves far-field geometry under-constrained (a cause of the end-of-clip "frontier" blur).
- **`gt_flow`** — likewise loaded, no flow loss.

**Missing entirely:**
- **Depth supervision** — none (despite available LiDAR depth).
- **Sky loss / sky model** — HUGSIM has no dedicated sky model; sky is handled only via semantic sky-masks ⇒ crude under the novel viewpoints the simulator drives. *(Planned fixes in `CLAUDE.md`: add depth supervision + adopt OmniRe's sky model/loss.)*
