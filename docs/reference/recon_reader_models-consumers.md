I now have all the facts needed. Here is the complete documentation.

---

# HUGSIM reconstruction: ground points, lidar, dynamic boxes, and smoke-test knobs

All paths are absolute under `/home/daeen/HUGSIM`. The two trainers are run in sequence: `train_ground.py` first (produces `ckpts/ground_chkpnt30000.pth`), then `train.py` (which **hard-codes loading `ground_chkpnt30000.pth`** — see caveat in §2).

## 1. CLI args + defaults

Both scripts use an identical 4-argument `ArgumentParser`; nearly all real "knobs" live in the YAML configs that get merged via OmegaConf, not on the CLI.

### `train_ground.py` (`main()`, lines 226–241)
| Arg | Default |
|---|---|
| `--base_cfg` | `"./configs/gs_base.yaml"` (train_ground.py:228) |
| `--data_cfg` | `"./configs/nusc.yaml"` (train_ground.py:229) |
| `--source_path` | `""` (train_ground.py:230) — if non-empty, overrides `cfg.source_path` (line 234-235) |
| `--model_path` | `""` (train_ground.py:231) — if non-empty, overrides `cfg.model_path` (line 236-237) |

Config merge: `cfg = OmegaConf.merge(OmegaConf.load(args.base_cfg), OmegaConf.load(args.data_cfg))` (train_ground.py:233).

### `train.py` (`main()`, lines 298–313) — identical signature/defaults
| Arg | Default |
|---|---|
| `--base_cfg` | `"./configs/gs_base.yaml"` (train.py:300) |
| `--data_cfg` | `"./configs/nusc.yaml"` (train.py:301) |
| `--source_path` | `""` (train.py:302) |
| `--model_path` | `""` (train.py:303) |

### Effective knobs come from the YAMLs (merged)

`configs/gs_base.yaml`:
- `model.sh_degree: 3`, `model.data_device: "cpu"`, `model.white_background: False`, `model.eval: True` (lines 1–7)
- `ground.n_sample: 10`, `ground.grid_len: 0.2`, `ground.min: -2`, `ground.range: 4` (lines 9–13) — these drive the ground-flatness distortion loss in `train_ground.py:102-109`.
- `opt.*`: `position_lr_init: 0.00016`, `position_lr_max_steps: 30000`, `densification_interval: 100`, `opacity_reset_interval: 3000`, `densify_from_iter: 500`, `densify_until_iter: 15000`, `densify_grad_threshold: 0.0002`, `percent_dense: 0.001`, `lambda_dssim: 0.2` (lines 15–34)
- **`train.iterations: 30000`** (line 37)
- **`train.checkpoint_iterations: [7000, 15000, 30000]`** (line 38)

`configs/nusc.yaml`: `semantic: True`, `affine: True`, `unicycle: True`, `uc_opt_pos: True`, `uc_fit_iter: 100`, `ignore_dynamic: False`, `data_type: nuscenes` (lines 1–9). It also sets placeholder `source_path: "sourcepath"` / `model_path: "modelpath"` (lines 1–2) which you must override via CLI. Other data configs exist: `kitti360.yaml`, `pandaset.yaml`, `waymo.yaml`, `waymo_gs_base.yaml`.

## 2. Default iteration count + how to run a SHORT smoke test

Default total iterations = **30000** (`gs_base.yaml:37`, read as `cfg.train.iterations` in both `train_ground.py:64` and `train.py:69`). Validation/checkpointing only happens at iterations in `cfg.train.checkpoint_iterations = [7000, 15000, 30000]` (`gs_base.yaml:38`; gated at `train_ground.py:134` and `train.py:169`).

**There is no CLI flag to reduce iterations** — you must edit YAML or pass an override config. To shorten a run, reduce both keys, e.g. make a copy of `gs_base.yaml` with:
```yaml
train:
  iterations: 200
  checkpoint_iterations: [200]
```
and pass it as `--base_cfg`. Note: `checkpoint_iterations` must contain a value ≤ `iterations`, otherwise `validation()`/`scene.save()` never run and nothing is written (the save block is gated by `if (iteration in cfg.train.checkpoint_iterations)`).

**Critical caveat for `train.py` smoke test:** `train.py:41` hard-codes
`torch.load(os.path.join(cfg.model_path, "ckpts", f"ground_chkpnt30000.pth"))`.
The filename literal `ground_chkpnt30000.pth` is fixed regardless of how few iterations you run `train_ground.py` for. So a short `train_ground.py` run that only checkpoints at, say, iter 200 writes `ckpts/ground_chkpnt200.pth` (filename built from `str(iteration)` at train_ground.py:138) and `train.py` will fail to find `ground_chkpnt30000.pth`. To smoke-test the full pipeline you must either (a) keep `train_ground.py` checkpointing at 30000, or (b) rename the ground checkpoint to `ground_chkpnt30000.pth` before running `train.py`.

**Reducing frames is data-driven, not a flag.** Train/test split is by frame index modulo, hard-coded per `data_type` in `readHUGSIMCameras` (dataset_readers.py:142-181). For `nuscenes`: `idx % 30 >= 24` → test, else train (lines 162-166). To use fewer frames you must subset `meta_data.json['frames']` in the source dataset. Other splits: kitti360 `idx%20` (142-148), kitti `idx%4` (152-160), waymo `idx%15>=12` (168-172), pandaset `idx>30 and idx%30>=24` (174-178).

Per-iteration cost is also affected by `cfg.unicycle` + `cfg.uc_fit_iter` (nusc default 100) — `create_unicycle_model` runs an inner optimization loop of `opt_iter` steps per track before training (train.py:50, dynamic_utils.py:193-199). Setting `unicycle: False` in the data cfg skips that (train.py:49-52).

## 3. Where val/test images + checkpoints are written (under `--model_path`)

### `train_ground.py`
- Output dirs created in `prepare_output` (lines 163–176): `<model_path>/ground/`, `<model_path>/ground/save_test/`, `<model_path>/ground/save_train/`; also writes `<model_path>/cfg.yaml` (line 176).
- Train preview renders: `<model_path>/ground/save_train/{iteration}_{image_name}.png` every 500 iters (`iteration % 500 == 10`, line 83-84).
- **Test rendered images:** `<model_path>/ground/save_test/{image_name}.png` — written in `validation()` only for the `'test'` config (lines 204-205).
- **Checkpoints:** `<model_path>/ckpts/ground_chkpnt{iteration}.pth` (line 137-138).
- Vis point cloud: `<model_path>/point_cloud_vis/iteration_{iteration}/ground.ply` (line 139).
- Metrics: `<model_path>/ground/results.json` (line 223-224).

### `train.py`
- Output dirs in `prepare_output` (lines 240–251): `<model_path>/`, `<model_path>/unicycle/`. `save_train` made at line 63, `save_test` made in `validation()` at line 254.
- Train preview renders: `<model_path>/save_train/{iteration}_{image_name}.png` every 500 iters (line 96-97).
- **Test rendered images:** `<model_path>/save_test/{image_name}.png` (validation, lines 276-277).
- **Checkpoints (static scene):** `<model_path>/ckpts/chkpnt{iteration}.pth` (line 171-172).
- **Per-object checkpoints:** `<model_path>/ckpts/dynamic_{iid}_chkpnt{iteration}.pth` (line 175).
- **Unicycle checkpoints:** `<model_path>/ckpts/unicycle_{track_id}.pth` (line 178) + plot `<model_path>/unicycle/{track_id}_{iteration}.png` (line 179).
- Gaussian vis plys via `scene.save(iteration)`: `<model_path>/point_cloud_vis/iteration_{iteration}/point.ply` and `dynamic_{iid}.ply` (scene/__init__.py:102-107).
- Metrics: `<model_path>/results.json` (line 295-296).
- Also copies on first run: `input.ply`, `meta_data.json`, `ground_param.pkl` into `<model_path>` (scene/__init__.py:60-62).

## 4. Exactly what point inputs ground_model / gaussian_model initialize from

### GroundModel — `train_ground.py`
- File: **`<source_path>/ground_points3d.ply`** loaded via `fetchPly` (train_ground.py:52), then `gaussians = GroundModel(cfg.model.sh_degree, pcd)` (line 53).
- `fetchPly` (dataset_readers.py:53-64) reads PLY `vertex` fields `x,y,z` into `positions` (Nx3); colors from `red,green,blue` / 255 if present, else SH-derived gray 0.5; normals zeroed. Returns `BasicPointCloud(points, colors, normals)`.
- `GroundModel.__init__` (ground_model.py:44-64): `_xyz = points` (float, cuda, line 45); `_features_dc/_features_rest` from `RGB2SH(colors)` (lines 46-51); semantic `_feats3D` is (N,20) one-hot with class index **1** set (sidewalk) (lines 53-55); rotation identity quaternion `[1,0,0,0]` (line 56); opacity init 0.99 (line 58); **scaling is only 2-D `(N,2)` init to `log(0.1)`** (line 59) — the y-scale is forced to `log(0.001)` at read time in `get_scaling` (lines 113-115), i.e. a flat ground plane in camera-y. **Frame:** points are in the same world frame as `points3d.ply`/cameras (no transform applied at load).

### GaussianModel (static background) — `train.py`
- File: **`<source_path>/points3d.ply`** — loaded in `readHUGSIMInfo` (dataset_readers.py:192-198) via `fetchPly`; **asserts the file exists** ("Requires for initialize 3d points as inputs", line 193-194). Passed as `scene_info.point_cloud` and consumed at `scene/__init__.py:89` → `gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)`.
- `GaussianModel.create_from_pcd` (gaussian_model.py:193-225): `_xyz = pcd.points` (line 196); features from `RGB2SH(pcd.colors)` (lines 197-200); `_feats3D` is (N,20) — random if `feat_mutable` (line 203, which it is: `train.py:42` passes `feat_mutable=True`), else one-hot class 13 (rider) (line 207); per-point scale from kNN distance `distCUDA2` → `log(sqrt(dist2))` repeated 3× (lines 212-213); rotation identity (line 214); opacity init via `inverse_sigmoid(0.1)` (line 217). **Frame:** world frame, no transform.
- The ground model is **not** re-initialized from points in `train.py`; it is restored from the ground checkpoint: `train.py:41-42` loads `ground_chkpnt30000.pth` and passes it as `ground_args` to `GaussianModel(...)`, which builds `self.ground_model = GroundModel(sh_degree, model_args=ground_args, finetune=True)` (gaussian_model.py:86-87, ground_model.py:65-66 `restore`). In `finetune=True` mode only `f_dc`, `f_rest`, `feats3D` are optimized (ground_model.py:68-73).

### LIDAR
There is **no direct lidar ingestion in any of these five files.** Lidar (if any) is assumed to have been baked offline into the `.ply` point clouds (`points3d.ply`, `ground_points3d.ply`) that `fetchPly` reads. No `.bin`/`.pcd`/lidar-sweep loading appears in `train.py`, `train_ground.py`, `dataset_readers.py`, `scene/__init__.py`, `gaussian_model.py`, `ground_model.py`, or `obj_model.py`. The only additional geometry file is `<source_path>/ground_param.pkl`, which is camera-pose data: in `train.py:35-37` it is unpickled as `cam_poses, _, _` and only `cam_poses[:, :3, 3]` (camera world positions) is used (passed to densify pruning as `cam_pos`, train.py:230). Confirming whether lidar feeds these plys would require inspecting the upstream preprocessing pipeline, not present here.

## 5. Dynamic-object / box representation that obj_model expects

There are two distinct data structures: **per-track box vertices (`verts`)** used to size/initialize the object Gaussians, and **per-frame instance poses (`dynamics`)** that place them. `ObjModel` itself stores neither — it only holds Gaussians in a **canonical object-local frame**; the box and poses live in `meta_data.json` and are consumed by `Scene` and the renderer.

### (a) `verts` — per-track box, from `meta_data.json['verts']`
- Loaded in `readHUGSIMCameras` (dataset_readers.py:88-92): `verts[k] = np.array(v)` keyed by string `track_id` (instance id). Skipped entirely if `ignore_dynamic` (line 89).
- One `ObjModel` is created per track id: `scene/__init__.py:53-54` `for track_id in scene_info.verts: self.dynamic_gaussians[track_id] = ObjModel(sh_degree, feat_mutable=False)`.
- Box dims derived from the vertex extents (scene/__init__.py:94):
  `l = x.max-x.min`, `h = y.max-y.min`, `w = z.max-z.min` — i.e. **dim order in the object/local frame is x=length, y=height, z=width**. So `verts` is an (8,3) (or N,3) array of corner points in object-local coordinates.
- Template init (scene/__init__.py:95-100): loads `utils/vehicle_template/benz_{data_type}.ply`, scales its points by `[l, h, w]`, paints gray 0.5, then `ObjModel.create_from_pcd(pcd, cameras_extent)`. So the object Gaussians are initialized from a **unit-ish car template scaled to the box, centered at the object origin** (template is presumed box-centered).

### `ObjModel` internal fields (obj_model.py)
- `__init__` (lines 37-82) starts all tensors empty; `feat_mutable=False` is passed for dynamics → `_feats3D` becomes a fixed (N,20) one-hot at class **13** (obj_model.py:157-159; note: in `create_from_pcd` the non-mutable branch sets index 13). Has optional `affine` appearance MLP (lines 68-82) and tcnn pos/dir encodings (lines 56-66).
- `create_from_pcd` (lines 144-176): `_xyz` (N,3) in **object-local frame**, `_features_dc`/`_features_rest` SH, `_scaling` (N,3) from kNN dist, `_rotation` (N,4) wxyz identity, `_opacity` `inverse_sigmoid(0.1)`. **No center/yaw/instance-id stored on the model** — those are extrinsic.
- `capture()` (lines 84-95) returns `(active_sh_degree, _xyz, _features_dc, _features_rest, _feats3D, _scaling, _rotation, _opacity, spatial_lr_scale)`.

### (b) `dynamics` — per-frame instance pose, from `meta_data.json['frames'][i]['dynamics']`
- Loaded per camera frame (dataset_readers.py:131-135): `dynamics[iid] = torch.tensor(dynamics_list[iid]).cuda()` keyed by the same string instance/track id. Carried onto each `Camera.dynamics` (cameras.py:24, 63). Skipped if `ignore_dynamic` (dataset_readers.py:132).
- Each value is a **4×4 box-to-world (B2W) homogeneous transform** — confirmed by usage:
  - Renderer (gaussian_renderer/__init__.py:104-109): `w_dxyz = (B2W[:3,:3] @ obj.get_xyz.T).T + B2W[:3,3]` (rotate+translate object-local points to world), and rotations composed via `B2W[:3,:3] @ drot`. So **center = `B2W[:3,3]`**, **orientation = `B2W[:3,:3]` rotation matrix** (yaw encoded in this matrix, not a scalar).
  - Unicycle fit (utils/dynamic_utils.py:164-170): center horizontal coords = `b2w[[0,2],3]` (x and z), **height = `b2w[1,3]`** (y is up/height axis), and yaw extracted as `roma.rotmat_to_euler('xzy', b2w[:3,:3])` then mapped `-eulers + pi/2` (line 167-168). This confirms the convention: **y is the vertical axis; yaw is rotation about y; the ground plane is x-z.** Consistent with the box dims (l=x, h=y, w=z) above.
- Instance ids: string keys, shared between `verts` (which ObjModel to use) and `dynamics` (per-frame pose). At render time the renderer iterates `viewpoint.dynamics.items()` and indexes `dynamic_gaussians[track_id]` (gaussian_renderer/__init__.py:104-105). If `unicycle` is on, the static per-frame `B2W` is replaced by a smoothed pose `unicycle_b2w(timestamp, model)` (lines 89-92), parameterized by fitted velocity/yaw and optional position offsets (dynamic_utils.py:180-189). `timestamp` comes from `frame['timestamp']` (dataset_readers.py:127), default `-1` if absent.

### Ambiguities / runtime checks
- The exact ordering/count of `verts` corners (8 vs more) is not asserted in code; only min/max extents are used (scene/__init__.py:94), so any point set bounding the box works. A runtime `print(np.array(meta_data['verts'][k]).shape)` would confirm.
- Whether `dynamics` values are exactly 4×4 (vs 3×4) is implied but not asserted — `B2W[:3,:3]` and `B2W[:3,3]` slicing (renderer) and `b2w[1,3]` (unicycle) require at least a 4-column, ≥3-row matrix. Confirm with `torch.tensor(dynamics_list[iid]).shape`.
- Lidar→ply provenance is outside these files; confirm by inspecting the dataset-prep scripts that generate `points3d.ply` / `ground_points3d.ply` / `ground_param.pkl`.