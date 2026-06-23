All data gathered. Compiling the final report.

---

# Source Scene Inventory — `/home/daeen/lidar_annotation/outputs/drivestudio_scene/000`

**Python env:** `python3` has `numpy 2.4.3` and `PIL 12.1.1` — both available. All inspection below used numpy/PIL directly (no fallback needed).

---

## 1. `frame_info.json` (full content + interpretation)

File: `…/000/frame_info.json` (2151 bytes). Full content:

```json
{
  "scene_name": "Ve46c4bc-C8e382e7ae29_f00951-f01200",
  "num_frames": 250,
  "frame_rate_hz": 10,
  "abs_frame_offset": 951,
  "vehicle_frame": "x=forward, y=left, z=up (rear axle)",
  "world_frame": "ENU axes, origin = vehicle-body position at frame 0",
  "lidar": { "channels": 128, "range_m": 175, "format": "Nx14 float32",
             "flow_units": "velocity m/s (divide by 10 for per-frame displacement)" },
  "cameras": [ {id:0 CAM_FRONT cam-rgb-front [1919,1055]},
               {id:1 CAM_FRONT_LEFT cam-rgb-front_left [1919,1535]},
               {id:2 CAM_FRONT_RIGHT cam-rgb-front_right [1919,1535]},
               {id:3 CAM_REAR_LEFT cam-rgb-back_left [1919,1535]},
               {id:4 CAM_REAR_RIGHT cam-rgb-back_right [1919,1535]},
               {id:5 CAM_REAR cam-rgb-back [1919,1535]} ],
  "notes": [...]
}
```

Interpretation:
- **250 frames @ 10 Hz** = 25 s clip; absolute source frames f00951–f01200 (`abs_frame_offset: 951`). Local frame `i` ↔ absolute frame `951+i`.
- **Vehicle frame:** x-forward, y-left, z-up, origin at rear axle (REP-103/FLU convention).
- **World frame:** ENU, origin = ego body pose at frame 0 (so `ego_pose/000.txt` rotation is non-identity but with zero translation — confirmed below).
- **`image_size` is `[W, H]`.** cam0 = `[1919, 1055]` (CROPPED, hood removed); cams 1–5 = `[1919, 1535]` (full).
- **Notes (verbatim, load-bearing):**
  - `extrinsics = inv([R_c|t_c])`, OpenCV camera axes (single calib source, 2026-05-26 Mobiltech).
  - front camera ships CROPPED set (1919x1055, hood removed) with `camera_K_cropped.json` intrinsics; sky/dynamic masks match that geometry.
  - `obj_to_world` rotated by `Rz(+pi/2)` wrt FocalFormer3D output so local +x is heading; translation shifted +h/2 to box center.
  - lidar flow from Flow4D (OpenSceneFlow `flow4d_best.ckpt`, zero-shot), ego-compensated, stored as **velocity m/s**; `flow_class` is REAL per-point (**1 dynamic / 0 static / -1 unknown**).
  - ground labels from Patchwork++ with vehicle-OBB hard override.
  - tracks: GRAE + teleport guard + fragment re-linking + yaw canonicalization (final fix 2026-06-04).

---

## 2. `instances/` JSON schema

Two files: `instances_info.json` (4,464,401 bytes) and `frame_instances.json` (61,875 bytes).

### `instances_info.json`
- Top-level: **dict, 152 keys** = string indices `"0"`..`"151"` (these are the instance KEYS, distinct from the `id` field).
- Per-instance schema (key union across ALL 152 instances is exactly these 4 keys):
  - `id` — string, e.g. `"1"` (1-based; differs from the dict key, which is 0-based).
  - `class_name` — string. Distribution: **`Vehicle: 67, Cyclist: 25, Pedestrian: 60`**.
  - `dimensions_lwh` — list[3] float (length, width, height), meters. Constant per instance.
  - `frame_annotations` — dict with exactly 3 keys (union across all instances):
    - `frame_idx` — list[int], the local frame indices where this instance is present (length = #observations).
    - `obj_to_world` — list of 4×4 row-major matrices (each a list of 4 lists of 4 floats, float64), one per `frame_idx`. Bottom row `[0,0,0,1]`. Upper-left 3×3 is rotation (z-axis rotation only in example → planar yaw), col-3 = translation (object center in world/ENU).
    - `box_size` — list[3] per frame `[l, w, h]` (matches `dimensions_lwh`, repeated per frame).

**ONE concrete full instance entry — dict key `"0"`:**
```
id:              "1"
class_name:      "Vehicle"
dimensions_lwh:  [4.583849906921387, 1.9865237474441528, 1.7651756405830383]   # l,w,h meters
frame_annotations.frame_idx: [0,1,2,…,22]   # 23 observations, frames 0-22
frame_annotations.obj_to_world[0] (4x4):
   [-0.7494206700527971, -0.6620941468534642, 0.0, 21.583142858541937]
   [ 0.6620941468534642, -0.7494206700527971, 0.0, 15.116084593756444]
   [ 0.0,                 0.0,                1.0,  1.1521444821621427]
   [ 0.0,                 0.0,                0.0,  1.0               ]
frame_annotations.box_size[0]: [4.583849906921387, 1.9865237474441528, 1.7651756405830383]
```
(`obj_to_world` is 23 such matrices; `box_size` is 23 copies of l,w,h. Translation z=1.152 ≈ h/2 above ground → box-center convention as noted.)

### `frame_instances.json`
- Top-level: **dict, 250 keys** = string frame indices `"0"`..`"249"`.
- Each value: **list[int]** = the instances_info DICT KEYS (0-based indices into instances_info, **not** the `id` field) visible in that frame.
- Per-frame count: **min 10, max 51, mean 28.6**.
- Cross-reference verified: the union of all referenced indices = exactly the 152 keys in `instances_info.json` (no dangling refs, no orphan instances).

**Concrete entries:**
```
"0":   [0,1,2,3,4,5,6,7,8,9]                              # 10 instances
"1":   [0,1,2,3,4,5,6,7,8,9,10]                            # 11
"125": [6,16,21,24,26,27,34,35,36,37,38,39,41,42,43,44,
        45,46,47,49,51,53,54,55,57,58,59,60,145,147,148,149,151]  # 33
"249": [6,21,88,101,102,113,120,125,129,131,133,134,135,137,144]  # 15
```

---

## 3. Calibration files

### `ego_pose/000.txt` — 4×4 row-major, ego→world (ENU), frame 0
```
-9.527801496450046e-01  3.034223943205300e-01  1.203482726258527e-02  0.0
-3.033030308895841e-01 -9.528331174246099e-01  1.078525809108246e-02  0.0
 1.473967081163679e-02  6.625780233006590e-03  9.998694120437270e-01  0.0
 0.0                    0.0                    0.0                    1.0
```
Interpretation: 3×3 rotation (~∼108° yaw about z), **translation = [0,0,0]** → consistent with "world origin = vehicle-body position at frame 0". 250 such files (`000.txt`..`249.txt`).

### `extrinsics/0.txt` (cam0) — 4×4. Per notes, this is `inv([R_c|t_c])`, OpenCV cam axes (camera→ego/vehicle, i.e. cam_to_vehicle):
```
 5.103077567881392e-05 -2.221595721168224e-02  9.997533867785501e-01  2.284920872598684
-9.999989191539879e-01 -1.442777285282240e-03  1.895188582282137e-05 -6.087199051681818e-04
 1.441222164804441e-03 -9.997523083822187e-01 -2.221605815171325e-02  1.319521316955056
 0.0                    0.0                    0.0                    1.0
```
Translation col-3 = `[2.2849, -0.00061, 1.3195]` m → front cam ~2.28 m ahead of, ~1.32 m above rear axle, ~centered laterally. Rotation maps OpenCV cam axes (x-right, y-down, z-forward) into vehicle FLU.

### `extrinsics/1.txt` (cam1, CAM_FRONT_LEFT) — 4×4:
```
 9.060823085781895e-01  2.723772160176026e-03  4.230930554830560e-01  1.569071975116996
-4.230728654829495e-01 -5.847542188084546e-03  9.060765288185865e-01  6.236012228466025e-01
 4.941979034605521e-03 -9.999793894326401e-01 -4.145411034498155e-03  1.552603560385003
 0.0                    0.0                    0.0                    1.0
```
Translation = `[1.5691, 0.6236, 1.5526]` m → forward-left mount (positive y = left), higher (~1.55 m). Rotation differs from cam0 (yaw toward front-left). 6 files total (`0.txt`..`5.txt`).

### Intrinsics — **9 values each, one per line.** Order is `[fx, fy, cx, cy, k1, k2, p1, p2, k3]` (4 pinhole + 5 OpenCV distortion: radial k1,k2, tangential p1,p2, radial k3). All 5 distortion terms are **0.0** (images are pre-undistorted — symlinks point into `undistorted`/`undistorted_cropped`).

`intrinsics/0.txt` (cam0, cropped 1919×1055):
```
fx = 971.2927482965297
fy = 976.1449638549668
cx = 968.9576615790623   (≈ W/2 = 959.5, slightly right)
cy = 781.689869863969    (< 1055 ✓ consistent with cropped 1055 height; ~74% down — hood-crop pushed principal point low in frame)
k1=k2=p1=p2=k3 = 0.0
```
`intrinsics/1.txt` (cam1, full 1919×1535):
```
fx = 959.2320486242315
fy = 959.4548420763508
cx = 951.6414106046795   (≈ W/2)
cy = 763.9040745605795   (≈ H/2 = 767.5 ✓ centered, full-frame)
k1=k2=p1=p2=k3 = 0.0
```
Comparison: cam0 has higher fy and a much lower-relative cy (because the crop removed the bottom hood band, so the principal point sits near the lower portion of the retained 1055-row image), whereas cam1's cy≈H/2 (uncropped). 6 intrinsics files.

---

## 4. Lidar — `lidar/000.bin` as float32 `(-1, 14)`

- File size **6,313,608 bytes** = 1,578,402 float32 = **112,743 × 14**. Shape `(112743, 14)`, dtype float32.
- **Important: this is NOT xyz-first.** Cols 0–2 are a constant per-frame ray origin; the actual point xyz is cols 3–5.

**First 3 rows (frame 000):**
```
row0: [ 1.0541  0.0073  1.9600  -23.9288   2.0538  12.0661  0  0  0  -1  0   40  0  0]
row1: [ 1.0541  0.0073  1.9600  -24.1767   0.8247  12.0078  0  0  0  -1  0   17  0  0]
row2: [ 1.0541  0.0073  1.9600  -16.8960  -0.2958   9.0176  0  0  0  -1  0  318  0  0]
```

**Per-column min/max (frame 000):**
| col | min | max | notes |
|----|-----|-----|------|
| 0 | 1.0541 | 1.0541 | constant (ray-origin x; lidar sensor x in ego frame) |
| 1 | 0.0073 | 0.0073 | constant (ray-origin y) |
| 2 | 1.9600 | 1.9600 | constant (ray-origin z; sensor ~1.96 m up) |
| 3 | -227.33 | 354.99 | point **x** (m) |
| 4 | -95.82 | 81.57 | point **y** (m) |
| 5 | -1.5276 | 43.97 | point **z** (m) |
| 6 | 0.0 | 0.0 | flow **vx** (m/s) — ALL ZERO in frame 000 |
| 7 | 0.0 | 0.0 | flow **vy** (m/s) — ALL ZERO in frame 000 |
| 8 | 0.0 | 0.0 | flow **vz** (m/s) — ALL ZERO in frame 000 |
| 9 | -1.0 | 1.0 | **flow_class** — uniques {-1, 0, 1} |
| 10 | 0.0 | 1.0 | **ground label** — uniques {0, 1} |
| 11 | 3.0 | 2874.0 | integer index (see below) |
| 12 | 0.0 | 0.0 | unused / reserved (all zero) |
| 13 | 0.0 | 0.0 | unused / reserved (all zero) |

**Column interpretation (confirmed against a dynamic frame, `125.bin`, where flow is nonzero):**
- **0–2** = lidar sensor / ray origin in ego frame, constant `[1.0541, 0.0073, 1.9600]` (identical across frames 000/001/125/249) — pairs with point xyz to form rays.
- **3–5** = point xyz (meters).
- **6–8** = scene-flow velocity **vx,vy,vz in m/s** (ego-compensated, Flow4D). In frame 000 all zero (first frame → no flow defined); in frame 125 cols 6–8 range e.g. col6 [-1.49,10.70], col7 [-1.83,2.33], col8 [-0.16,0.03]. Matches note "divide by 10 for per-frame displacement" (10 Hz).
- **9** = `flow_class`, REAL per-point: **1 dynamic / 0 static / -1 unknown** (exactly matches frame_info note). Frame 000 counts: `{-1: 69042, 0: 43540, 1: 161}`. Frame 125 counts: `{0: 111002, 1: 1312, -1: 928}`. (In frame 000, most points are class -1 "unknown" because flow is undefined on the first frame.)
- **10** = binary ground label (Patchwork++ + vehicle-OBB override): {0,1}; frame000 `{0:69278, 1:43465}` → ~38.5% ground.
- **11** = integer-valued index, range 3–2877, 1810–2127 unique values per frame (e.g. `[211,164,67,184,270,…]`). Too large for 128-channel ring (would be 0–127); most likely an **azimuth/scan-column index or original point index**, NOT the lidar ring. **Ambiguous** — would need the writer code to confirm; a runtime check: correlate col 11 against azimuth `atan2(y,x)` of cols 3–4 to test the azimuth-bin hypothesis.
- **12, 13** = reserved, all zero across all frames inspected.

**Flow sanity (frame 125):** for class==1 points |v| mean 3.88 m/s, max 10.70 m/s; for class==0 (static) |v| mean 0.016 m/s, max 1.49 m/s — confirms ego-compensation (static ≈ 0) and m/s units.

Per-frame point counts vary: 000=112,743; 001=112,926; 125=113,242; **249=21,895** (far fewer — likely end-of-clip / sparse return frame; flag for downstream). 250 `.bin` files total.

---

## 5. Resolution + mask polarity (cam0 vs cam1)

| file | size (W×H) | mode | dtype | unique pixel values |
|------|-----------|------|-------|---------------------|
| `images/000_0.jpg` (cam0) | **1919×1055** | RGB | uint8 | 0–255 |
| `images/000_1.jpg` (cam1) | **1919×1535** | RGB | uint8 | 0–255 |
| `sky_masks/000_0.png` (cam0) | 1919×1055 | L | uint8 | **{0, 255}** |
| `sky_masks/000_1.png` (cam1) | 1919×1535 | L | uint8 | **{0, 255}** |
| `ego_masks/0.png` (cam0) | 1919×1055 | L | uint8 | **{0}** only |
| `ego_masks/1.png` (cam1) | 1919×1535 | L | uint8 | **{0, 255}** |
| `dynamic_masks/all/000_0.png` (cam0) | 1919×1055 | L | uint8 | {0, 255} |
| `dynamic_masks/all/000_1.png` (cam1) | 1919×1535 | L | uint8 | {0, 255} |
| `dynamic_masks/vehicle/000_0.png` (cam0) | 1919×1055 | L | uint8 | {0, 255} |
| `dynamic_masks/human/000_0.png` (cam0) | 1919×1055 | L | uint8 | **{0}** only |

**Polarity (fraction of pixels, 255 = foreground/masked):**
- **sky_masks:** sky cam0 = 25.82% white; cam1 = 15.47% white. → **255 = sky**, 0 = non-sky. (Upper image region; plausible sky fraction.)
- **ego_masks:** cam0 = 100% zero (no ego/hood pixels — because the cropped front image already removed the hood, note confirms); cam1 = 2.89% white. → **255 = ego/self-vehicle (hood/body)**, 0 = scene. cam0 ego mask is effectively empty.
- **dynamic_masks:** all/cam0 = 0.30% white, all/cam1 = 0.11% white; vehicle/cam0 = 0.30% white (identical to "all" here → all dynamic pixels are vehicles in this cam0 frame); human/cam0 = 0% white (no humans projected in cam0 frame 000). → **255 = dynamic-object pixel**, 0 = static/background. (`all` = union of `vehicle` ∪ `human`.)

**Symlinks (confirmed) into `/home/daeen/new_ourdata/preprocessed/`:**
- `images/000_0.jpg` → `…/preprocessed/undistorted_cropped/cam-rgb-front/Ve46c4bc-C8e382e7ae29__cam-rgb-front__f00951__t1779931925260485.jpg`
- `images/000_1.jpg` → `…/preprocessed/undistorted/cam-rgb-front_left/…__f00951__t1779931925259046.jpg`
- `sky_masks/000_0.png` → `…/preprocessed/sky_masks/cam-rgb-front/f00951_sky.png`
- `sky_masks/000_1.png` → `…/preprocessed/sky_masks/cam-rgb-front_left/f00951_sky.png`

Note the source-path asymmetry: cam0 images come from `undistorted_cropped/`, cams 1+ from `undistorted/` (matches the cropped-vs-full geometry). Frame index 0 ↔ filename token `f00951` (= abs_frame_offset 951). `dynamic_masks/*` and `ego_masks/*` are regular files (not symlinks).

---

## 6. Counts per subdir

| subdir | total files | per-camera (cam0..cam5) | cardinality |
|--------|------------|--------------------------|-------------|
| `images/` | **1500** | 250 each (all 6) | 6 cams × 250 frames ✓ |
| `sky_masks/` | **1500** | 250 each | 6 × 250 ✓ |
| `dynamic_masks/all/` | **1500** | 250 each | 6 × 250 ✓ |
| `dynamic_masks/vehicle/` | **1500** | (250 each) | 6 × 250 ✓ |
| `dynamic_masks/human/` | **1500** | (250 each) | 6 × 250 ✓ |
| `ego_masks/` | **6** | one static mask per camera (`0.png`..`5.png`) | per-camera, frame-independent |
| `ego_pose/` | **250** | — | one 4×4 per frame (`000.txt`..`249.txt`) |
| `lidar/` | **250** | — | one `.bin` per frame (`000.bin`..`249.bin`) |
| `extrinsics/` | **6** | `0.txt`..`5.txt` | one per camera |
| `intrinsics/` | **6** | `0.txt`..`5.txt` | one per camera |

**Confirmed: 6 cameras × 250 frames = 1500** image/mask files in each of `images`, `sky_masks`, `dynamic_masks/{all,vehicle,human}`. Per-camera split is exactly 250 each. ego_masks are per-camera (6, static), and ego_pose/lidar are per-frame (250 each).

---

### Open / ambiguous items (need code or runtime check to fully resolve)
1. **Lidar col 11** semantics (azimuth-bin index vs original point index vs something else) — value range 3–2877, integer, ~1810–2127 unique/frame; not the 128-ch ring. Resolve by inspecting the lidar writer or correlating with azimuth.
2. **Lidar cols 12–13** are all zero in every frame inspected — reserved/unused; their intended meaning isn't observable from data alone.
3. **Frame 249 lidar** has only 21,895 points vs ~112k elsewhere — verify whether end-of-clip frames are truncated/sparse before relying on them.
4. Intrinsics distortion 5-tuple order assumed `[k1,k2,p1,p2,k3]` (OpenCV) — all zeros here, so order can't be verified from values; confirm against `camera_K_cropped.json` / `calib.json` if the exact order matters downstream.