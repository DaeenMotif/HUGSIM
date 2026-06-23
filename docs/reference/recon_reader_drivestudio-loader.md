I have all authoritative facts confirmed. The point-in-box test at `driving_dataset.py:239-244` confirms symmetric `±size/2` (center origin), with `size[0]` along local x. Now I'll cross-check the OPENCV2DATASET application order to be precise about the extrinsics convention.

The matrix `OPENCV2DATASET` (waymo_sourceloader.py:31-33) maps OpenCV-cam axes → Waymo-cam(=vehicle-aligned) axes, applied as `cam_to_ego = cam_to_ego @ OPENCV2DATASET` (line 82). This means the on-disk `extrinsics/C.txt` is a cam-to-ego matrix expressed in Waymo camera axes (x-front/y-left/z-up). I have everything needed.

# Authoritative semantics of `/home/daeen/lidar_annotation/outputs/drivestudio_scene/000` (Waymo "drivestudio_scene" layout)

Cross-checked against drivestudio's **writer** (`datasets/waymo/waymo_preprocess.py`) and **reader** (`datasets/waymo/waymo_sourceloader.py` + base `pixel_source.py`/`lidar_source.py`). All on-disk shapes/values in your scene match the stock layout; the only additions are an extra `dimensions_lwh` field per instance and a 6th camera (id 5 / `CAM_REAR`) — drivestudio Waymo natively defines only 5 cameras.

## World / coordinate conventions (drivestudio)
- **Waymo vehicle (ego) frame:** `x=front, y=left, z=up`. Stated explicitly at `waymo_sourceloader.py:30-32` ("waymo coordinate system: x front, y left, z up") and `pixel_source.py:770` ("aabb direction: x, y, z: front, left, up"). Your `frame_info.json:6` (`"x=forward, y=left, z=up (rear axle)"`) is consistent.
- **OpenCV camera frame:** `x=right, y=down, z=front` (`waymo_sourceloader.py:29`, `:80`). This is the axis convention the renderer assumes for camera rays; your `frame_info.json:71` note ("extrinsics = inv([R_c|t_c]), OpenCV camera axes") refers to the camera-axis convention but see the extrinsics caveat below.
- **World frame:** drivestudio re-bases world to the **first loaded ego pose**. The reader computes `ego_to_world = inv(ego_to_world_start) @ ego_to_world_current` for every artifact (`waymo_sourceloader.py:98`, `:135`, `:230`, `:369`). On disk, ego_pose is the raw Waymo global pose (ENU). Your `frame_info.json:7` ("ENU axes, origin = vehicle-body position at frame 0") matches the *re-based* world the reader builds.

## `ego_pose/NNN.txt` — 4×4 vehicle→world (ENU global)
- Writer: `waymo_preprocess.py:337-342` writes `frame.pose.transform` reshaped to 4×4. In Waymo this is **vehicle(ego)→global(ENU)**.
- Semantics: **ego/vehicle-to-world**, world = Waymo global ENU. Translation column is the absolute global position (your re-based files have `[0,0,0]` translation at frame 000, consistent with origin re-basing being baked in upstream; the bottom-right is 1, last row `[0,0,0,1]`).
- Reader never uses these as-is; it always forms `inv(start) @ current` (`waymo_sourceloader.py:90-98`). So downstream "world" = first-frame-relative ENU.
- `NNN` = zero-padded frame index (`{frame_idx:03d}`, `waymo_preprocess.py:340`). One file per lidar/ego frame (250 here).

## `extrinsics/C.txt` — 4×4 camera→ego (in Waymo camera axes), NOT OpenCV axes
- Writer: `waymo_preprocess.py:233-246` writes `camera.extrinsic.transform` (Waymo's `extrinsic` = **camera→vehicle**). Filename `{i}.txt` with `i = camera.name - 1`, i.e. id-0..4.
- Direction: **cam-to-ego** (camera→vehicle), confirmed by reader variable name and use: `cam_to_ego = np.loadtxt(... "extrinsics" ...)` then `cam2world = ego_to_world @ cam_to_ego` (`waymo_sourceloader.py:74`, `:102`).
- **Axis caveat (important):** the on-disk matrix is expressed in **Waymo camera axes (x=front, y=left, z=up)**, the standard Waymo camera-extrinsic convention — NOT OpenCV axes. The reader explicitly converts OpenCV→Waymo *after* loading: `cam_to_ego = cam_to_ego @ OPENCV2DATASET` (`waymo_sourceloader.py:82`, `:127`), with
  `OPENCV2DATASET = [[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]]` (`waymo_sourceloader.py:31-33`).
  So the stored matrix maps **Waymo-camera-axes → ego**; right-multiplying by `OPENCV2DATASET` turns OpenCV-axis rays into Waymo-camera axes first. Verify your front extrinsic `extrinsics/0.txt`: first column ≈ `[0, -1, 0]`, third column ≈ `[+1, 0, 0]`, translation `[2.285, -0.0006, 1.320]` — that is the classic Waymo front-camera extrinsic (camera +z(front-axis col 3) points to vehicle +x/front, camera +x(col1) points to vehicle -y/right), i.e. **Waymo camera axes, mounted ~2.28 m forward, 1.32 m up**. This is consistent with drivestudio's expectation, so the `OPENCV2DATASET` post-multiply is required and correct for your file.
  → Re your `frame_info.json:71` note "OpenCV camera axes": the matrix is cam→ego, but the camera-axis basis stored on disk is the Waymo basis (front/left/up), which is what drivestudio's loader assumes. If your generator instead wrote OpenCV-axis extrinsics, the `@ OPENCV2DATASET` step would double-rotate; the column structure above indicates Waymo axes were written, so it is compatible. **Runtime check to disconnect ambiguity:** project lidar (vehicle frame) into the front image using `K @ inv(cam_to_ego @ OPENCV2DATASET)[:3]` and confirm points land on objects — that validates the axis basis end-to-end.

## `intrinsics/C.txt` — 9 values: `fx, fy, cx, cy, k1, k2, p1, p2, k3`
- Writer: `waymo_preprocess.py:236` writes `list(camera.intrinsic)` verbatim (Waymo intrinsic vector).
- Exact order (reader, `waymo_sourceloader.py:53,59-60`):
  - index 0 = `fx` (f_u), 1 = `fy` (f_v), 2 = `cx` (c_u), 3 = `cy` (c_v)
  - 4 = `k1`, 5 = `k2`, 6 = `p1`, 7 = `p2`, 8 = `k3`
  - i.e. distortion order is **k1, k2, p1, p2, k3** (radial k1/k2, tangential p1/p2, radial k3), the OpenCV `[k1,k2,p1,p2,k3]` layout.
- Reader builds `K=[[fx,0,cx],[0,fy,cy],[0,0,1]]` and `distortions=[k1,k2,p1,p2,k3]` (`waymo_sourceloader.py:70-71`). Intrinsics are scaled by `load_size/original_size` (`:62-69`).
- **Caveat:** stock Waymo loader comment at `waymo_sourceloader.py:54` says "we did **not** use distortion parameters for simplicity" — distortion is only applied if `data_cfg.undistort=True` (`pixel_source.py:249-256`). Your `intrinsics/0.txt` has all 5 distortion values = `0.0` (front cam = the cropped/pre-rectified set per `frame_info.json:72`), so undistort is a no-op regardless. Values: `fx=971.29, fy=976.14, cx=968.96, cy=781.69`.

## `lidar/NNN.bin` — flat float32, reshape `(-1, 14)`; column order
- Writer: `waymo_preprocess.py:307-322` `np.column_stack((origins, points, flows, ground_label, intensity, elongation, laser_ids))`, saved `astype(np.float32).tofile()`.
- Reader: `np.memmap(..., dtype=np.float32).reshape(-1, 14)` (`waymo_sourceloader.py:395-399`). Column map (`waymo_sourceloader.py:391-413`):
  | cols | field | notes |
  |---|---|---|
  | 0:3 | `origins` (x,y,z) | ray origin, **vehicle/lidar frame** (Waymo: lidar frame == vehicle frame, `waymo_sourceloader.py:355-356`) |
  | 3:6 | `points` (x,y,z) | 3D point, vehicle frame |
  | 6:9 | `flows` (fx,fy,fz) | **velocity m/s**; reader divides by 10 for per-frame displacement (`:478-479`) |
  | 9 | `flow_class` | int-as-float. Stock Waymo writes the range-image flow class {-1 no-label,0 bg,1 vehicle,2 ped,3 sign,4 cyclist} (`waymo_preprocess.py:298-305`). Your `frame_info.json:74` overrides this to a **real per-point label: 1 dynamic / 0 static / -1 unknown** (Flow4D-derived). |
  | 10 | `ground_label` | bool-as-float; reader casts `.bool()` (`:413,:481`). `True`=ground. From Patchwork++ + OBB override per `frame_info.json:75`. |
  | 11 | `intensity` | not consumed by reader ("we don't collect intensities", `:414`) |
  | 12 | `elongation` | not consumed |
  | 13 | `laser_ids` | `0=TOP,1=FRONT,2=SIDE_LEFT,3=SIDE_RIGHT,4=REAR` (`waymo_sourceloader.py:405`). `only_use_top_lidar` keeps `col13==0` (`:404-406`). |
- Points/origins/flows are rotated into (re-based) world by `lidar_to_worlds[t]` at load time (`:432-441`); flows rotated by rotation-only.
- Your file: `6,313,608 bytes / 4 = 1,578,402 floats / 14 = 112,743 rows` — clean Nx14, shape confirmed.

## `instances/instances_info.json` + `frame_instances.json`
- Writer: `waymo_preprocess.py:456-536`. Reader schema doc: `waymo_sourceloader.py:185-205`.
- **`instances_info.json`** keyed by **simplified/compacted instance id** (string "0","1",... — remapped to contiguous `0..N-1` at `waymo_preprocess.py:521-534`). Each value:
  - `id`: original Waymo track id (int). In stock code this is `l.id` (a long string hash) → here it's an int (your scene: `"0".id == 1`). Reader sets `instances_true_id = arange(num_instances)` and ignores `id` for indexing (`waymo_sourceloader.py:219`).
  - `class_name`: one of `Vehicle / Pedestrian / Cyclist` (only `WAYMO_DYNAMIC_CLASSES` are saved; `waymo_preprocess.py:469-470`). Maps to node type via `OBJECT_CLASS_NODE_MAPPING` = Vehicle→RigidNodes, Pedestrian→SMPLNodes, Cyclist→DeformableNodes (`waymo_sourceloader.py:21-25`).
  - `frame_annotations`: parallel arrays:
    - `frame_idx`: list of frame indices where the instance is present.
    - `obj_to_world`: list of 4×4 (row-major nested lists), **object→world (Waymo global ENU)**. Writer: `pose = frame_pose @ o2v` (`waymo_preprocess.py:507`), i.e. object→vehicle composed with vehicle→world. Reader re-bases: `inv(ego_to_world_start) @ obj_to_world` (`waymo_sourceloader.py:229-231`). → **obj-to-world, NOT obj-to-ego.**
    - `box_size`: `[length, width, height]` = Waymo `[box.length(dim x, along heading), box.width(dim y), box.height(dim z, up)]` (`waymo_preprocess.py:513-519`). **Order = (l, w, h).**
  - **`dimensions_lwh`** (non-stock, your scene only): duplicate of `box_size` per-frame value, `[l,w,h]`; confirmed identical to `box_size[0]` (`[4.5838, 1.9865, 1.7652]`). Stock drivestudio ignores this field.
- **`frame_instances.json`** keyed by **frame index** (string), value = list of simplified instance ids present in that frame (`waymo_preprocess.py:464,531-534`; reader `:237-238` builds `per_frame_instance_mask`). Your scene: 250 frames; frame 0 lists ids `[0..9,...]`.
- **Box / pose convention (authoritative, confirmed downstream):**
  - **Origin = box CENTER** (not bottom-center). Writer puts translation at `box.center_x/y/z` (`waymo_preprocess.py:490-504`), and the point-in-box test is symmetric `±size/2` on all three axes (`driving_dataset.py:239-244`) ⇒ center origin. Your `frame_info.json:73` note ("translation shifted +h/2 to box center") is the step your generator does to convert FocalFormer3D bottom-center → Waymo center; after that shift it matches drivestudio's center convention. ✔ consistent.
  - **Local axes:** object local `+x = heading/length (size[0])`, `+y = width (size[1])`, `+z = up/height (size[2])`. The o2v matrix is a pure yaw `Rz(heading)` with columns `[c,-s,0;s,c,0;0,0,1]` (`waymo_preprocess.py:500-504`) ⇒ local +x maps to the heading direction in vehicle frame. Your `frame_info.json:73` ("Rz(+pi/2) so local +x is heading") is the canonicalization to reach exactly this convention. ✔
  - **Yaw reference & sign:** `heading` = angle to rotate vehicle **+x (front)** to the box's front-face normal, normalized `[-pi, pi)`, **CCW positive about +z (up)** — standard right-handed yaw (`waymo_preprocess.py:492-496`). It is baked into the rotation block of `obj_to_world`; there is no separate stored scalar yaw — orientation lives entirely in the 3×3 of `obj_to_world`.
  - **Instance-id consistency:** ids are consistent across frames within `instances_info` (same simplified id tracks the same object); `instances_size` is the per-instance **mean** box_size over its valid frames (`waymo_sourceloader.py:259`). Instances never seen in the selected `[start,end)` window are filtered out (`:248-253`).

## Masks — naming `{frame:03d}_{cam}.png`, value polarity
All masks are read as `Image.open(...).convert("L")` then thresholded `np.array > 0` (so any nonzero pixel = "on"). Your scene uses {0, 255}.
- **`sky_masks/{frame}_{cam}.png`**: reader `pixel_source.py:226-228, 353-375`. **255 (nonzero) = SKY**, 0 = not-sky. NEAREST resize (`:364`). Your `sky_masks/000_0.png`: shape `(1055,1919)`, values `[0,255]`. (Writer doesn't generate sky masks in `waymo_preprocess.py`; they come from `datasets/tools/extract_masks.py` / SegFormer in the stock pipeline — your generator produced equivalents.)
- **`dynamic_masks/{all,human,vehicle}/{frame}_{cam}.png`**: subfolders `all` (Vehicle+Pedestrian+Cyclist), `human` (Ped+Cyclist), `vehicle` (Vehicle) — `waymo_preprocess.py:344-353`. **255 (nonzero) = DYNAMIC/moving** object pixel; built by max-pooling object speed and thresholding `>1.0 m/s` then `*255` (`waymo_preprocess.py:440-451`). Reader: `dynamic_masks` = all, plus separate `human_masks`/`vehicle_masks` (`pixel_source.py:211-225, 283-351`). Your `all` and `vehicle` have `[0,255]`; `human` is all-`0` (no moving humans in this scene). The reader prefers `fine_dynamic_masks/` if that dir exists (`pixel_source.py:198-204`) — you only have coarse `dynamic_masks/`.
- **`ego_masks/{cam}.png`** (per-camera, time-invariant): **255 = ego-car body pixel** to be masked out. **Caveat:** stock drivestudio does **not** read masks from the scene's `ego_masks/` dir. `CameraData.load_egocar_mask` reads `data/ego_masks/{dataset_name}/{cam_id}.png` (`pixel_source.py:266`), polarity `np.array > 0` (`:279`). So the `ego_masks/` in your scene dir is in a non-stock location and would be ignored by the unmodified loader unless your fork repoints it. Your `ego_masks/0.png`: shape `(1055,1919)`, all-`0` (empty mask = no ego body occlusion for front cam).

## Quick caveats / non-stock deltas to flag for your pipeline
1. **6th camera (id 5 / CAM_REAR):** stock drivestudio Waymo defines only cam ids 0–4 (`waymo_preprocess.py:241 "for i in range(5)"`, `AVAILABLE_CAM_LIST=[0,1,2,3,4]` `waymo_sourceloader.py:41`, and `DATASETS_CONFIG` — check `datasets/dataset_meta.py`). Loading cam 5 requires the dataset config to list it and `dataset_meta.py` to define its `camera_name`/`original_size`; otherwise it will KeyError. (Runtime check: confirm `DATASETS_CONFIG["waymo"]` has entry `5`.)
2. **`dimensions_lwh`** field is ignored by stock reader (it uses `box_size`).
3. **`ego_masks/` directory location** differs from stock (`data/ego_masks/<dataset>/<cam>.png`).
4. **`flow_class` (lidar col 9) semantics differ** from stock Waymo (yours: 1/0/-1 dynamic/static/unknown per `frame_info.json:74`; stock: 0–4 class id). Anything keying off stock flow_class values would misinterpret it; the stock reader only stores it as `flow_classes` and doesn't branch on specific values in `load_lidar`.
5. **Distortion** is present in the layout but unused unless `undistort=True`; your front-cam distortion is all-zero anyway.

Key source files: `/home/daeen/drivestudio/datasets/waymo/waymo_preprocess.py`, `/home/daeen/drivestudio/datasets/waymo/waymo_sourceloader.py`, `/home/daeen/drivestudio/datasets/waymo/waymo_utils.py`, `/home/daeen/drivestudio/datasets/base/pixel_source.py`, `/home/daeen/drivestudio/datasets/base/lidar_source.py`, `/home/daeen/drivestudio/datasets/driving_dataset.py`.