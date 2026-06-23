I now have complete, verified facts. Returning the documentation.

---

# HUGSIM recon dataloader: exactly what it opens from `--source_path` and every convention it assumes

## Entry points / control flow

- `scene/__init__.py:18` checks `os.path.exists(os.path.join(args.source_path, "meta_data.json"))`. If present it prints `"Found meta_data.json file, assuming HUGSIM format data set!"` and calls `sceneLoadTypeCallbacks['HUGSIM'](args.source_path, data_type, ignore_dynamic)` (`scene/__init__.py:20`). Otherwise it hard-asserts `"Could not recognize scene type!"` (`scene/__init__.py:22`). **There is exactly one supported format; it is keyed entirely on `meta_data.json`.**
- `sceneLoadTypeCallbacks = {"HUGSIM": readHUGSIMInfo}` (`scene/dataset_readers.py:210-212`).
- `readHUGSIMInfo` → `readHUGSIMCameras` (`scene/dataset_readers.py:186-207`).

**The Camera class itself does NOT build `world_view_transform`/`full_proj_transform`.** `scene/cameras.py` only stores `K` (3×3+) and `c2w` as CUDA float tensors (`cameras.py:22-23`). The view/projection math lives in `utils/graphics_utils.py` (functions `getWorld2View`, `getWorld2View2`, `getProjectionMatrix` exist there but are **not called** by this loader/Camera path) and the actual rasterization in `gaussian_renderer/__init__.py` uses `gsplat` directly from `c2w` and `K`. So the answers below trace the convention through the renderer, which is what training actually consumes.

---

## (a) Camera pose convention

**Stored as cam-to-world (`c2w`), 4×4.**
- `c2w = np.array(frame['camtoworld'])` (`dataset_readers.py:96`), read straight from JSON key `camtoworld`. No transpose, no negation, no axis flip applied in the loader.
- `cameras.py:23`: `self.c2w = torch.from_numpy(c2w).float().cuda()`.

**world-to-cam is computed only at render time by inverting `c2w`:**
- `gaussian_renderer/__init__.py:160`: `viewmats=torch.linalg.inv(viewpoint.c2w)[None, ...]  # [C, 4, 4]` passed to `gsplat.rendering.rasterization`.
- `proj_uv` confirms: `w2c = torch.linalg.inv(cam.c2w)[:3, :]`, then `c_xyz = (w2c[:3,:3] @ xyz.T).T + w2c[:3,3]`, then `i_xyz = intr @ c_xyz` (`__init__.py:51-55`).

**OpenCV convention (x-right, y-down, z-forward).** Evidence:
- `gsplat` rasterization takes `viewmats` (world→cam) and pinhole `Ks` and assumes a +Z-forward OpenCV camera. No OpenGL projection matrix is constructed for the gsplat path.
- `create_dynamic_mask.py:55-58` (the project's own projection code) uses `xyz_cam = w2c @ points`, then `valid_depth = xyz_cam[:, 2] > 0` (points in front have **+Z**), then `xy_screen = (K @ xyz_cam)[:2] / xyz_cam[2]` — a standard OpenCV pinhole projection. This proves z-forward, and that K maps camera coords with +Z depth.
- The KITTI-360 generator writes `"camera_model": "OPENCV"` into meta_data (`data/kitti360/load.py:166`).

**Code that "builds R, T":** there is no explicit R/T split in this loader — it keeps the full `c2w` matrix. The legacy helpers in `utils/graphics_utils.py` (`getWorld2View(R,t)` at line 31 does `Rt[:3,:3]=R.transpose(); Rt[:3,3]=t`) are present but unused by the HUGSIM path. The relevant transform is `viewmat = inv(c2w)` (`__init__.py:160`).

**No `full_proj_transform` is built.** Projection is the raw 3×3 `K` fed to gsplat (`Ks=viewpoint.K[None, :3, :3]`, `__init__.py:161`). The OpenGL-style `getProjectionMatrix` (`graphics_utils.py:51-72`) is dead code on this path.

---

## (b) Intrinsics

- Read as `intrinsic = np.array(frame['intrinsics'])` (`dataset_readers.py:129`), stored verbatim as `CameraInfo.K`.
- **Expected layout: a 3×3 (or larger) matrix `K`, indexed `[:3, :3]`** when used: `Ks=viewpoint.K[None, :3, :3]` (`__init__.py:161, 199`) and `intr = cam.K[:3, :3]` (`__init__.py:51`). The data generators write a **4×4** homogeneous K (`data/kitti360/load.py:188-191` builds a 4×4 `vk` with `[fx,0,u0,0; 0,fy,v0,0; 0,0,1,0; 0,0,0,1]`), and the loader slices `[:3,:3]`. So fx,fy on diagonal, cx,cy in the third column — standard pinhole K. **Not** fx/fy/cx/cy as a flat vector and **not** FoV.
- **No distortion handling anywhere in the loader.** `camera_model: "OPENCV"` is written to meta_data but no distortion coefficients are read or applied; cameras are assumed already rectified/undistorted (KITTI-360 fisheye is rectified to virtual perspective upstream in `data/kitti360/load.py` `virtual_perspect`). Distortion is a pre-baking assumption.

---

## (c) near / far

**Not in the dataloader, not in meta_data.** They are hard-coded constants at the rasterization call:
- `gaussian_renderer/__init__.py:168-169`: `near_plane=0.01, far_plane=500` (dynamic+static render).
- `gaussian_renderer/__init__.py:213-214`: same `near_plane=0.01, far_plane=500` (ground render).

`CameraInfo`/`Camera` carry no near/far fields. (The unused `getProjectionMatrix(znear, zfar, ...)` in `graphics_utils.py:51` would take them as args but is not on this path.)

---

## (d) Scene normalization / recentering

**No recentering, no scaling, no translate is applied inside the loader.** Poses are assumed pre-baked into world coordinates.

- `getNerfppNorm` (`dataset_readers.py:36-51`) is effectively a **stub**: it loops collecting `cam.c2w[:3, 3:4]` into `cam_centers` (line 47), defines an inner `get_center_and_diag`, but then **ignores all of it** and unconditionally returns `{'radius': radius}` with `radius = 10` hard-coded (lines 49-51). The center/diag computation is dead.
- `cameras_extent = scene_info.nerf_normalization["radius"]` → always `10` (`scene/__init__.py:68`).
- `getWorld2View2(R, t, translate, scale)` in `graphics_utils.py:38-49` does support translate/scale recentering, but is **not called** by this loader.
- Recentering IS expected to be pre-baked upstream: KITTI-360 generator multiplies every pose by `inv_pose` of the reference frame (`data/kitti360/load.py:175, 212`: `c2w = np.dot(inv_pose, c2w)`), so world origin = first camera/ego frame. The loader assumes this is already done.

So: **scene normalization is pre-baked into poses; the loader applies none and uses a fixed extent of 10.**

---

## (e) Images, sky masks, dynamic masks, ego masks

All derived from `frame['rgb_path']` via **string substitution on the path** (no globbing of directories; the file list is exactly `meta_data['frames']`). Base path: `rgb_path = os.path.join(path, frame['rgb_path'].replace('./', ''))` (`dataset_readers.py:98`).

- **RGB image** (`dataset_readers.py:98-102`): `imread(rgb_path)`. `image_name` is built as `'_'.join([parent_dir, filename_without_ext])` (line 101). Stored as uint8; later normalized: `loadCam` does `gt_image = cam_info.image[..., :3] / 255.` (`cameras.py:58`) — takes first 3 channels, drops alpha.

- **Semantics 2D** (`dataset_readers.py:104-108`): `rgb_path.replace("images","semantics").replace('.png','.npy').replace('.jpg','.npy')`. Loaded with `np.load` if it exists. **Remapping applied:** `semantic_2d[(semantic_2d==14)|(semantic_2d==15)] = 13` (line 108) — collapses classes 14,15 into 13. Stored as long tensor `[1,H,W]` (`cameras.py:50`).
  - **Sky id = 10** in this label scheme (Cityscapes-train-id style used by InverseForm). Confirmed indirectly: `merge_depth_wo_ground.py:79` keeps points where `smts > 1` (sky=10 is kept out of *ground*, but road=0/1 excluded from non-ground reconstruction). The "vehicle/dynamic" classes are 11,12,13,14,15,18 (`create_dynamic_mask.py:50`). Sky handling in training is via the semantic feature channels, not a separate sky-mask file.

- **Optical flow** (`dataset_readers.py:110-114`): `rgb_path.replace("images","flow").replace('.png','_flow.npy').replace('.jpg','_flow.npy')`. `np.load` if exists, else `None`.

- **Depth** (`dataset_readers.py:116-120`): `rgb_path.replace("images","depth").replace('.png','.pt').replace('.jpg','.pt')`. Loaded via `torch.load(..., weights_only=True)` — a `.pt` tensor, not npy.

- **Mask (dynamic / ego mask)** (`dataset_readers.py:122-125`): `rgb_path.replace("images","masks").replace('.png','.npy').replace('.jpg','.npy')`. `np.load` if exists. Cast to bool: `self.mask = torch.from_numpy(mask).bool()` (`cameras.py:36`).
  - **Polarity: `True` = KEEP (valid, static), `False` = masked-out (dynamic object pixels).** Proven by the generator `create_dynamic_mask.py:79`: it builds `mask` = True where a dynamic-object 3D box projects onto matching vehicle-semantic pixels, then saves **`~mask`** (`np.save(..., ~mask)`). So stored mask is False on dynamics.
  - Consumed in training with that polarity: `train.py:106` `gt_semantic[:, ~mask] = ...` and `train.py:111` `gt_image[:, ~mask] = image[:, ~mask].detach()` — i.e. where `~mask` (the masked/dynamic region) the GT is overwritten by the render, only when `cfg.ignore_dynamic` is set. So `mask==False` regions are excluded from supervising the static model.
  - There is **no separate dedicated "ego mask" file** in this loader; ego/self-occlusion is expected to be folded into this same `masks/*.npy` if used. The only mask the loader reads is `masks/`.

**Note:** semantics, flow, depth, mask are all **optional** — missing files yield `None`, no error.

---

## (f) Lidar / point cloud

**At training time the loader opens exactly one PLY: `points3d.ply`** (`dataset_readers.py:192`): `ply_path = os.path.join(path, "points3d.ply")`. If absent → `assert False, "Requires for initialize 3d points as inputs"` (line 194). Parsed by `fetchPly` (lines 53-64):
- Columns used: `vertices['x','y','z']` → `positions` (N×3) (line 56). Colors from `red,green,blue` /255 if present, else gray SH (lines 57-62). Normals zeroed (line 63). Returns `BasicPointCloud(points, colors, normals)`.
- **Frame: WORLD coordinates** (same world as `c2w`). Confirmed by the generator `merge_depth_wo_ground.py:99`: `local_points_w = (c2w[:3,:3] @ local_points.T).T + c2w[:3,3]` before writing `points3d.ply`. (`points3d.ply` here is built from RGB-D back-projection masked by `dynamic_mask & (smts>1)`, downsampled — i.e. *static, non-ground* points; raw lidar is one possible depth source but the PLY consumed is in world frame regardless.)

**Lidar (`.bin`) is NOT read by the training dataloader.** Raw lidar appears only in data-prep: e.g. `data/nusc/load.py:64` `np.fromfile(lidar_fn, dtype=np.float32).reshape([-1,5])[:, :3]` (5 cols: x,y,z,intensity,ring; only xyz kept), transformed by lidar pose and written to `ground_lidar.ply`. The runtime loader never touches `.bin`.

**`ground_param.pkl` and `ground_points3d.ply`:** the loader (`scene/__init__.py:62`) copies `ground_param.pkl` from `source_path` into the model dir (so it is **required to exist** when `loaded_iter` is falsy, or `shutil.copyfile` raises). `train.py:35` opens `os.path.join(cfg.source_path,'ground_param.pkl')`. `train_ground.py:52` reads `os.path.join(cfg.source_path,'ground_points3d.ply')`. These are consumed by the ground model, not by `readHUGSIMCameras`.

---

## (g) 3D boxes / dynamic-object instances

Two structures, both from `meta_data.json`, both gated by `not ignore_dynamic`:

**1. `verts` (per-instance canonical box corners), top level of meta_data** (`dataset_readers.py:88-92`):
- `verts_list = meta_data['verts']`; for each instance id `k`, `verts[k] = np.array(v)`.
- Each entry is an **8×3** array of box corner offsets. Generated as `cano_verts * bsize` (`data/kitti360/load.py:101`), where:
  - `cano_verts` (`load.py:87-88`) = the 8 unit-cube corners at `±0.5` in each axis: `[[0.5,0.5,0.5],[0.5,0.5,-0.5],[0.5,-0.5,0.5],[0.5,-0.5,-0.5],[-0.5,0.5,-0.5],[-0.5,0.5,0.5],[-0.5,-0.5,-0.5],[-0.5,-0.5,0.5]]`.
  - `bsize = np.linalg.norm(R, axis=0)` — the box dimensions are encoded as the column norms of the annotation rotation matrix `R` (KITTI-360 stores scaled rotation). **Dim order = (x,y,z) = (length, height?, width?)** per axis as-is; note these are **column norms**, so dim order follows the object's own R columns.
  - **Center = geometric box center** (corners are symmetric `±0.5`), i.e. **center-of-box, NOT bottom-center.**
  - `verts` are in the **object/canonical local frame** (centered at origin), independent of pose.

**2. `dynamics` (per-frame, per-instance pose), inside each frame** (`dataset_readers.py:131-135`):
- `dynamics_list = frame['dynamics']`; for each instance id `iid`: `dynamics[iid] = torch.tensor(dynamics_list[iid]).cuda()`.
- Each value is a **4×4 box-to-world matrix `B2W`** (object→world). Generated `data/kitti360/load.py:108`: `B2W = inv_pose @ P` where `P=[R/|R| , T]` is box→original-world and `inv_pose` rebases to the reference frame.
- **Instance-id handling across frames:** keyed by string id `iid`; the *same* `iid` appears in multiple frames' `dynamics` (each giving that frame's `B2W`), while a single canonical `verts[iid]` is shared across all frames. In `scene/__init__.py:53-54,90-100`, one `ObjModel` Gaussian set is created per `track_id` in `verts`, initialized from a template scaled by the verts' per-axis extents: `l,h,w = verts[:,0].ptp, verts[:,1].ptp, verts[:,2].ptp` (lines 94) — so the **dim order read back is x→l, y→h, z→w**.
- **At render time** (`gaussian_renderer/__init__.py:104-109`): the object Gaussians are posed into world by `w_dxyz = (B2W[:3,:3] @ xyz.T).T + B2W[:3,3]` and rotations composed `B2W[:3,:3] @ drot`. There is **no separate yaw scalar** in the runtime path — full 3×3 rotation from `B2W` is used. (Yaw appears only in the optional `unicycle_b2w` model, `__init__.py:60-68`, via `roma.euler_to_rotmat('xzy', [...-pred_yaw+pi/2])` — yaw about the **Y axis** with a `+pi/2` offset and **negated** sign; that is the unicycle motion-model path, not the meta_data box path.)

So box convention: **object-centered corners (`verts`, 8×3, ±0.5 unit cube × dims) + per-frame 4×4 B2W (object→world)**; no explicit yaw/center-bottom in the consumed format — orientation is the full rotation embedded in B2W.

---

## Complete list of every path/glob the training loader touches under `--source_path`

From `readHUGSIMCameras` / `readHUGSIMInfo` / `Scene.__init__` (the actual recon dataload path):

| Path (relative to `--source_path`) | How | Required? | Code ref |
|---|---|---|---|
| `meta_data.json` | `open(...); json.load` | **Yes** (gates format detection) | `scene/__init__.py:18`, `dataset_readers.py:85` |
| `points3d.ply` | `fetchPly` (`PlyData.read`) | **Yes** (asserts if missing) | `dataset_readers.py:192-194` |
| `ground_param.pkl` | `shutil.copyfile` to model dir | **Yes** when not resuming (`loaded_iter` falsy) | `scene/__init__.py:62` |
| `<frame.rgb_path>` e.g. `images/<cam>/<frame>.png\|.jpg` | `imread` | **Yes** (one per frame in `meta_data['frames']`) | `dataset_readers.py:98-102` |
| `semantics/<cam>/<frame>.npy` (images→semantics, ext→.npy) | `np.load` if exists | Optional | `dataset_readers.py:105-107` |
| `flow/<cam>/<frame>_flow.npy` (images→flow, .png/.jpg→_flow.npy) | `np.load` if exists | Optional | `dataset_readers.py:110-112` |
| `depth/<cam>/<frame>.pt` (images→depth, ext→.pt) | `torch.load(weights_only=True)` if exists | Optional | `dataset_readers.py:116-118` |
| `masks/<cam>/<frame>.npy` (images→masks, ext→.npy) | `np.load` if exists | Optional | `dataset_readers.py:122-124` |

Additional files read by sibling training code (not by `readHUGSIMCameras` itself, but under the same `--source_path` during a recon run): `ground_param.pkl` (`train.py:35`), `ground_points3d.ply` (`train_ground.py:52`).

**Important globbing note:** the loader does **not** `glob` image directories. The exact file set is enumerated from `meta_data['frames']` (`dataset_readers.py:94-95`); all auxiliary paths are derived by `str.replace` on each frame's `rgb_path`. Filenames must contain the literal substring `images` in the path for the replace-based derivation to find `semantics`/`flow`/`depth`/`masks` siblings, and extensions must be `.png` or `.jpg`.

## Train/test split convention (data_type dependent, `dataset_readers.py:142-181`)
Split is by frame index modulo, **not** random and **not** from any file: `kitti360` (line 142), `kitti` (152), `nuscenes` (`idx%30>=24`→test, line 163), `waymo` (`idx%15>=12`→test, 169), `pandaset` (`idx>30 and idx%30>=24`→test, 175). Any other `data_type` → `NotImplementedError` (line 181). `data_type` is a runtime arg (default `'kitti360'`, `scene/__init__.py:33`), not stored in meta_data — **a runtime check of how `--data_type`/config is set is needed to know the actual split for a given dataset.**

## Ambiguities requiring a runtime check
- **Exact semantic label scheme / sky id**: inferred as Cityscapes-train-id (sky=10, vehicles 11–18) from `create_dynamic_mask.py:50` and the `14|15→13` remap (`dataset_readers.py:108`), but the actual `.npy` content depends on the upstream segmenter (InverseForm). Verify by inspecting a `semantics/*.npy` unique values.
- **K matrix exact stored shape (3×3 vs 4×4)**: loader slices `[:3,:3]` so both work; generators emit 4×4. Check `np.array(frame['intrinsics']).shape` in an actual `meta_data.json`.
- **`verts` per-axis dim order (which axis is length vs width vs height)**: it is whatever the object R columns were; downstream code treats x→l, y→h, z→w (`scene/__init__.py:94`). Confirm against a real instance if exact metric dims matter.