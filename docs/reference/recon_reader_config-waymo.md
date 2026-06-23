The renderer reads `viewpoint.width`/`viewpoint.height` per-camera (not a global config). This confirms per-camera resolution is fully data-driven. I have everything needed.

# HUGSIM Waymo Config Enumeration + Custom-Config Decision

## How `train.py` loads configs (critical structural fact)

`train.py:298-312` (`main()`):
- `train.py:300` — `--base_cfg` default `./configs/gs_base.yaml`
- `train.py:301` — `--data_cfg` default `./configs/nusc.yaml`
- `train.py:305` — `cfg = OmegaConf.merge(OmegaConf.load(args.base_cfg), OmegaConf.load(args.data_cfg))`

**The data cfg (`waymo.yaml`) is merged ON TOP OF the base cfg.** The base cfg is NOT auto-selected per dataset — it is whatever `--base_cfg` points to, default `gs_base.yaml`. **`waymo_gs_base.yaml` is never loaded automatically**; you must pass `--base_cfg ./configs/waymo_gs_base.yaml` explicitly to use it. So a Waymo run that just does `--data_cfg configs/waymo.yaml` (and omits `--base_cfg`) silently uses `gs_base.yaml` (sh_degree 3, densify_until 15000), not the Waymo base (sh_degree 1, densify_until 10000).

`--source_path`/`--model_path` CLI args override the placeholder strings in the yamls (`train.py:306-309`).

---

## `configs/waymo.yaml` — every field (file: `/home/daeen/HUGSIM/configs/waymo.yaml`)

| line | field | value | meaning |
|---|---|---|---|
| 1 | `source_path` | `"sourcepath"` | placeholder; overridden by `--source_path`. Dir must contain `meta_data.json`, `points3d.ply`, `ground_param.pkl` |
| 2 | `model_path` | `"modelpath"` | placeholder; overridden by `--model_path`. Output dir |
| 3 | `semantic` | `True` | enables semantic CE loss (`train.py:32,102-108`); requires `semantics/*.npy` per image |
| 4 | `affine` | `True` | per-camera affine color transform in GaussianModel (`train.py:42`) |
| 5 | `unicycle` | `False` | no unicycle dynamic-vehicle motion model (`train.py:49-52`) |
| 6 | `uc_reg` | `False` | unicycle regularization off |
| 7 | `uc_fit_iter` | `100` | unused when `unicycle=False` |
| 8 | `ignore_dynamic` | `False` | keep dynamic objects (`train.py:105,110`, `dataset_readers.py:89,132`) |
| 9 | `data_type` | `waymo` | dispatch key for loaders |

**Note:** `waymo.yaml` does NOT define `uc_opt_pos`. `train.py:140,198` reference `cfg.uc_opt_pos`. With `unicycle: False` line 198's `cfg.unicycle and cfg.uc_opt_pos` short-circuits before reading it, but line 140 `if cfg.uc_opt_pos and ...` reads it unconditionally → **`cfg.uc_opt_pos` is undefined for waymo and will raise `omegaconf.errors.ConfigAttributeError` at line 140 every iteration after the loss section is reached.** `nusc.yaml` defines `uc_opt_pos: True`; `waymo.yaml`, `kitti360.yaml`, `pandaset.yaml` do NOT. This is a latent bug independent of your scene — runtime check: run one training iteration; if it crashes at `train.py:140`, add `uc_opt_pos: False` to the data cfg. **This is a field you will need to add regardless of camera setup.**

**What `waymo.yaml` does NOT contain:** no camera count/ids, no width/height, no near/far, no intrinsics, no scene scale, no SH degree, no iteration schedule, no densification, no class names, no cam-subset list. All of those come from either the base cfg or the data directory.

---

## `configs/gs_base.yaml` (default base) vs `configs/waymo_gs_base.yaml`

Files: `/home/daeen/HUGSIM/configs/gs_base.yaml`, `/home/daeen/HUGSIM/configs/waymo_gs_base.yaml`. Identical except two lines:

| field | gs_base.yaml | waymo_gs_base.yaml | meaning |
|---|---|---|---|
| `model.sh_degree` | **3** (`gs_base.yaml:2`) | **1** (`waymo_gs_base.yaml:2`) | max spherical-harmonics degree; ramped +1 every 1000 iters (`train.py:78-79`) |
| `opt.densify_until_iter` | **15000** (`gs_base.yaml:29`) | **10000** (`waymo_gs_base.yaml:29`) | iteration after which densification stops (`train.py:208,228`) |

Common fields (both files):
- `model.data_device: "cpu"` (line 3) — GT images stored on CPU (`cameras.py:61` via `args.model.data_device`)
- `model.white_background: False` (line 4) → black bg `[0,0,0]` (`train.py:54-55`)
- `model.convert_SHs_python: False` (5), `model.compute_cov3D_python: False` (6), `model.eval: True` (7)
- `ground.n_sample: 10`, `ground.grid_len: 0.2`, `ground.min: -2`, `ground.range: 4` (lines 9-13) — ground-model sampling. **Note `train.py:118-119` hardcodes `N_sample=10`, `grid_length=0.2` and `train.py:127` hardcodes `-2 + 4*rand` — it does NOT read `cfg.ground.*`; those yaml ground fields are effectively dead in `train.py`** (likely read by `train_ground.py`).
- `opt.position_lr_init: 0.00016`, `position_lr_final: 1.6e-06`, `position_lr_delay_mult: 0.01`, `position_lr_max_steps: 30000` (15-19)
- `opt.feature_lr: 0.0025`, `opacity_lr: 0.05`, `scaling_lr: 0.001`, `rotation_lr: 0.001`, `semantic_lr: 0.01` (20-24)
- `opt.percent_dense: 0.001` (25)
- `opt.densification_interval: 100` (26), `opacity_reset_interval: 3000` (27), `densify_from_iter: 500` (28), `densify_grad_threshold: 0.0002` (30)
- `opt.lambda_dssim: 0.2` (32) — RGB loss `(1-0.2)*L1 + 0.2*ssim_loss` (`train.py:114`)
- `opt.lambda_smt: 1.0` (33), `opt.lambda_dist: 1.0` (34) — declared but **not referenced in `train.py`** (the 3D-distort loss at `train.py:117-137` is added with coefficient 1.0 hardcoded, not via `lambda_dist`)
- `train.iterations: 30000` (37), `train.checkpoint_iterations: [7000, 15000, 30000]` (38)

Semantic class count: loss hardcodes **20 channels** — `train.py:107` `.view(-1, 20)`. Class names live in `utils/semantic_utils.py` (Cityscapes-style label table; not in any yaml). Not scene-configurable.

---

## Camera count / ids / resolution / scale — ALL data-driven (not in any yaml)

There is **no camera-list, resolution, near/far, or intrinsics field anywhere in the configs.** They are read at load time:

- **Cameras + intrinsics + resolution come from `<source_path>/meta_data.json`** — `dataset_readers.py:85-140`. Per-frame: `camtoworld` (96), `rgb_path` (98), `intrinsics` (129). **There is no fixed camera count or camera-id whitelist** — every frame in `meta_data['frames']` becomes a camera. A "camera" is identified only by `image_name = "<parent_dir>_<filename>"` (`dataset_readers.py:100-101`).
- **Width/height are taken directly from each image file**, per-camera, with **no resize/downscale anywhere**: `dataset_readers.py:138-139` `height=image.shape[0], width=image.shape[1]` from `imread(rgb_path)` (102). `cameras.py:39-40` re-derive `image_width/height` from the actual tensor. The renderer uses these per-camera values: `gaussian_renderer/__init__.py:162-163,208-209` `width=viewpoint.width, height=viewpoint.height`. **No global resolution assumption — mixed per-camera sizes are fully supported by the data path.** (`PILtoTorch` resize in `general_utils.py:23-24` is not on this code path.)
- **Scene scale / normalization is HARDCODED, not configurable:** `getNerfppNorm` (`dataset_readers.py:36-51`) ignores camera positions and **always returns `{'radius': 10}`** (line 49). This becomes `scene.cameras_extent` (`scene/__init__.py:68`), used for densify/prune extent (`train.py:230`) and point init (`scene/__init__.py:89,100`). Same for all data_types — not something a custom yaml can change.
- **Near/far:** no near/far field exists in any config or in the camera dataclass. Not configurable via yaml.

### Waymo-specific data-loader behavior (data_type == "waymo")

- **Train/test split** (`dataset_readers.py:168-172`): `if idx % 15 >= 12: test else train`. i.e. of every 15 consecutive frames, the last 3 are held out as test. This **assumes frames are ordered so that `idx % 15` cleanly partitions** — for a 6-camera rig this depends on the ordering of frames in `meta_data.json` (interleaved-by-camera vs grouped-by-frame). Runtime check: inspect `meta_data['frames']` ordering; with 250 frames × 6 cams = 1500 entries, the split is purely positional and may put whole cameras or whole timesteps into test unevenly. Not a yaml issue but worth verifying.
- **Unicycle camera filter** (`utils/dynamic_utils.py:147-148`): for `data_type=='waymo'` it selects `cameras = [cam for cam in train_cams if 'cam_1' in cam.image_name]`. **This is dead for your run because `unicycle: False`.** But note: it keys on the substring `'cam_1'` in the image_name, i.e. the upstream Waymo convention names dirs `cam_0..cam_4`. Your scene uses names like `CAM_FRONT` (nuscenes-style). If you ever flip `unicycle: True` with `data_type: waymo`, this filter finds zero cameras. The nuscenes branch (`dynamic_utils.py:150`) is the one that matches `CAM_FRONT`.

---

## Comparison against OUR scene & DECISION

Our scene: 6 cams (CAM_FRONT, CAM_FRONT_LEFT/RIGHT, CAM_REAR_LEFT/RIGHT, CAM_REAR); CAM_FRONT = 1919×1055 (hood cropped), others 1919×1535; fx≈971.3 fy≈976.1 cx≈968.96 cy≈781.69; already undistorted pinhole, zero distortion; 250 frames @10Hz.

### What does NOT require config changes
- **Camera count (6) and camera ids:** not configured anywhere; loader takes whatever is in `meta_data.json`. No change needed.
- **Image width/height (per-camera, incl. non-uniform front vs others):** fully data-driven and per-camera; renderer honors `viewpoint.width/height` individually. **Non-uniform sizes (1919×1055 vs 1919×1535) are NOT a problem for the config or the render/train loop** — there is no uniform-size assumption in `dataset_readers.py`, `cameras.py`, or `gaussian_renderer/__init__.py`. (Caveat: this assumes the per-camera `intrinsics` K in `meta_data.json` already matches each image's actual pixel dimensions — esp. that CAM_FRONT's `cy` reflects the hood-crop. The cx/cy≈968.96/781.69 you quote look like the full ~1919×1535 frame; for the cropped 1055-tall front image, `cy` must be reduced by the number of rows removed from the top, or left as-is if rows were removed from the bottom. **Runtime check: confirm CAM_FRONT's K in `meta_data.json` is the post-crop intrinsic, height 1055.** This is a data-prep concern, not a yaml field.)
- **Intrinsics / pinhole / zero-distortion:** intrinsics are read as a 3×3 (or 4×4) K from `meta_data.json` (`dataset_readers.py:129`); the pipeline is pinhole-only and has no distortion field. Already-undistorted pinhole images are exactly what it wants. No change.
- **Near/far, scene scale, SH-degree-ramp cadence, densify cadence, class count (20):** none are scene-specific knobs you'd tune for this; scale is hardcoded to 10.

### What DOES require attention
1. **`uc_opt_pos` missing → crash.** `waymo.yaml` lacks `uc_opt_pos`, but `train.py:140` reads `cfg.uc_opt_pos` unconditionally. **Add `uc_opt_pos: False`.** (Confirm via one-iteration run; if it doesn't crash at `train.py:140` in your installed version, skip — but the current file as read will crash.)
2. **Base cfg is not auto-selected.** If you want the Waymo-tuned base (sh_degree 1, densify_until 10000), you MUST pass `--base_cfg ./configs/waymo_gs_base.yaml`. Omitting it uses `gs_base.yaml` (sh_degree 3, densify_until 15000). Decide which you want; this is a CLI flag, not a yaml edit.

### Decision

**`configs/waymo.yaml` does NOT work as-is** — but the only hard blocker is the missing `uc_opt_pos` field (a pre-existing bug, unrelated to your 6-camera/non-uniform-resolution setup). Your camera count, camera ids, and mixed per-camera image sizes need **no config changes** because all of those are read from `meta_data.json` per-camera and never assumed uniform.

**Recommended: create `configs/custom.yaml`** (copy of `waymo.yaml`) with one added field, then run with the Waymo base:

```yaml
# /home/daeen/HUGSIM/configs/custom.yaml
source_path: "sourcepath"
model_path: "modelpath"
semantic: True            # set False if you have no semantics/*.npy (else readHUGSIMCameras finds none and semantic loss is skipped, but cfg.semantic=True still enters train.py:32/102)
affine: True
unicycle: False
uc_reg: False
uc_opt_pos: False         # ADDED — prevents ConfigAttributeError at train.py:140
uc_fit_iter: 100
ignore_dynamic: False
data_type: waymo
```

Exact fields to change vs `waymo.yaml`:
- **ADD** `uc_opt_pos: False` (required).
- **Keep** `data_type: waymo` (this drives the `idx % 15` train/test split at `dataset_readers.py:169`; if your `meta_data.json` frame ordering doesn't suit a 15-frame stride hold-out, that split logic — not the yaml — is what you'd need to revisit).
- **Consider** `semantic: False` if you are not producing `semantics/*.npy` (otherwise `train.py:32` builds the CE loss; it's only applied when files exist via `dataset_readers.py:106`, but setting it False avoids confusion).

Run command:
```
python train.py --base_cfg ./configs/waymo_gs_base.yaml --data_cfg ./configs/custom.yaml --source_path <our_scene> --model_path <out>
```

**Non-uniform image size (front 1919×1055 vs others 1919×1535): NOT a problem** for the config or the train/render code — verified there is no uniform-resolution assumption (`dataset_readers.py:137-140`, `cameras.py:39-40`, `gaussian_renderer/__init__.py:162-163,208-209`). The only related risk is data-side: ensure each camera's K in `meta_data.json` matches its own image dimensions (especially CAM_FRONT's `cy` after the hood crop).