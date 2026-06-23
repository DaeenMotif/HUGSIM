I now have a complete picture. Here is the full reconnaissance report.

---

# HUGSIM Export + Closed-Loop Simulation Requirements

## 1. `eval_render/export_scene.py` — what it reads from `--model_path` and writes to `--output_path`

### CLI flags (`export_scene.py:124-129`)
```
--model_path   (str)          # trained scene dir to read FROM
--output_path  (str)          # minimized scene dir to write TO
--iteration    (int, =30_000) # which checkpoint number to pull
--ver0         (action=store_true)  # if set => from_ver0=True => strip optimizer/redundant state
```
Entry: `export_single_scene(args.model_path, args.output_path, args.iteration, args.ver0)` (`export_scene.py:131`).

### What it READS from `--model_path` (the trained dir)
- `ckpts/chkpnt{iteration}.pth` — the scene/background Gaussian checkpoint (`export_scene.py:69`).
- `ckpts/dynamic_*_chkpnt{iteration}.pth` — one per dynamic object; glob (`export_scene.py:82`). The object id is parsed as `os.path.basename(...).split("_")[1]` (`:83`).
- `ckpts/unicycle_*.pth` — unicycle motion models, copied verbatim (`export_scene.py:96`).
- `cfg.yaml` — full training OmegaConf config (`export_scene.py:105`).
- `ground_param.pkl` (`export_scene.py:111`).
- `meta_data.json` (`export_scene.py:117`).

### What it WRITES to `--output_path` (the minimized scene dir)
| Output file | Source | Notes |
|---|---|---|
| `scene.pth` | `chkpnt{iteration}.pth` | `export_scene.py:70` |
| `dynamic_{id}.pth` | `dynamic_{id}_chkpnt{iteration}.pth` | `export_scene.py:84` — note **rename**: `chkpnt{iter}` suffix is dropped |
| `unicycle_*.pth` | copied as-is (same basename) | `export_scene.py:97` |
| `cfg.yaml` | loaded, `model_path` rewritten to `output_path`, re-saved | `export_scene.py:105-107` |
| `ground_param.pkl` | copy | `export_scene.py:111` |
| `meta_data.json` | copy | `export_scene.py:117` |

### `--ver0` behavior — the minimized schema
When `--ver0` is set, `load_and_remove_redundant()` (`export_scene.py:13-59`) re-saves `(simplified_params, iteration)` dropping training-only tensors. The **full** trained checkpoint `model_params` is unpacked as a 15+-element list (`export_scene.py:21-38`):

```
model_params[:13] =
  active_sh_degree, xyz, features_dc, features_rest, feats3D,
  scaling, rotation, opacity,
  max_radii, grad_accum, denom, optim,   # <-- UNUSED, dropped
  spatial_lr_scale
model_params[13] = appearance_model        (affine; only if load_with_affine)
model_params[14] = ground_model_params      (only if scene=True)
```

**Scene `scene.pth` simplified schema** (`load_and_remove_redundant(..., load_with_affine=True, out_with_affine=True, scene=True)`, `export_scene.py:41-57`):
```
[ active_sh_degree, xyz, features_dc, features_rest, feats3D,
  scaling, rotation, opacity, spatial_lr_scale,
  appearance_model.state_dict(),    # affine appended
  ground_model_params ]             # appended last
```
i.e. it removes `max_radii, grad_accum, denom, optim` (optimizer/densification state). Saved as `torch.save((model_param, iteration), "scene.pth")`.

**Dynamic `dynamic_{id}.pth`** is exported with `load_with_affine=True, out_with_affine=False, scene=False` (`export_scene.py:87`) → the simplified list has **no** appended affine state_dict and **no** ground params; just the 9 core fields ending in `spatial_lr_scale`.

If `--ver0` is NOT set, all four ckpt categories are `shutil.copy`'d verbatim (`export_scene.py:75-93`), but **still renamed** to `scene.pth` / `dynamic_{id}.pth`.

### Note re. naming consistency with the simulator
The simulator's planner expects per-agent dynamic weights at `os.path.join(args[5], 'gs.pth')` (`plan.py:39,52`) where `args[5]` is the realcar model path, NOT the exported `dynamic_{id}.pth`. The `dynamic_{id}.pth` files exported here correspond to the commented-out path in `plan.py:37`. So the live closed-loop dynamic agents are loaded from the **3DRealCar asset dir** (`gs.pth` + `wlh.json`), not from `export_scene.py`'s `dynamic_{id}.pth` outputs. This is ambiguous and worth a runtime check: which dynamic source the chosen scenario actually uses depends on `plan_list[*][6]` controller type and whether `cfg.scenario` references exported dynamics. `render.py` (offline) does use the scene's own dynamic gaussians via `Scene`.

---

## 2. `closed_loop.py` — required inputs and the ABSOLUTE paths to edit

### CLI args (`closed_loop.py:111-117`)
```
--scenario_path  (required)  # e.g. configs/benchmark/nuscenes/scene-0383-medium-00.yaml
--base_path      (required)  # e.g. configs/sim/waymo_base.yaml
--camera_path    (required)  # e.g. configs/sim/waymo_camera.yaml
--kinematic_path (required)  # e.g. configs/sim/kinematic.yaml
--ad             (default "uniad"; one of uniad|vad|ltf)   # closed_loop.py:138-145
--ad_cuda        (default "1")                              # CUDA device for the AD subprocess
```

### Config merge + derived paths (`closed_loop.py:119-135`)
```python
cfg = OmegaConf.merge({"scenario":...},{"base":...},{"camera":...},{"kinematic":...})
cfg.base.output_dir = cfg.base.output_dir + args.ad          # :129  (string concat)
model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)   # :131
model_config = OmegaConf.load(os.path.join(model_path, 'cfg.yaml'))       # :132  <-- the exported cfg.yaml
cfg.update(model_config)                                                  # :133  pulls in model.*, affine, data_type, model_path
output = os.path.join(cfg.base.output_dir, cfg.scenario.scene_name+"_"+cfg.scenario.mode)  # :135
```
So `cfg.base.model_base/<scene_name>/` MUST be a directory produced by `export_scene.py` (it must contain `cfg.yaml`, `scene.pth`, `ground_param.pkl`). The exported `cfg.yaml` is what supplies `cfg.model.sh_degree`, `cfg.model.white_background`, `cfg.affine`, `cfg.data_type`, and `cfg.model_path` consumed in `hug_sim.py`.

### ABSOLUTE paths in `*_base.yaml` that MUST be edited for this machine
All point at `/nas/users/hyzhou/...` (the original authors' NAS) and do not exist here.

**`configs/sim/waymo_base.yaml` (all 6 lines):**
```
realcar_path: /nas/users/hyzhou/PAMI2024/release/3DRealCar                     (:1)
model_base:   /nas/users/hyzhou/PAMI2024/release/ss/scenes/waymo               (:2)  <-- exported scenes root
uniad_path:   /nas/users/hyzhou/code/UniAD_Sim/tools/e2e.sh                     (:3)
vad_path:     /nas/users/hyzhou/code/VAD_Sim/tools/e2e.sh                       (:4)
ltf_path:     /nas/users/hyzhou/code/navsim/ltf_e2e.sh                          (:5)
output_dir:   /nas/users/hyzhou/PAMI2024/release/outputs/benchmark/out/waymo_   (:6)
```
- `model_base` (`:2`) is the most load-bearing: `model_path = model_base/<scene_name>` (`closed_loop.py:131`) and `cfg.model_path` is used in `hug_sim.py:41,69` to load `ground_param.pkl` and `scene.pth`.
- `realcar_path` (`:1`) is joined onto every `plan_list[*][5]` (`hug_sim.py:37-38`) → dynamic agent assets (`gs.pth`, `wlh.json`).
- `uniad_path`/`vad_path`/`ltf_path` (`:3-5`) → the AD shell script launched via `zsh` (`launch_ad.py:11`).
- `output_dir` (`:6`) → where all sim outputs land.

**Note (nuScenes only):** `nuscenes_base.yaml` additionally has `HD_map.path` and `HD_map.version` (`nuscenes_base.yaml:7-9`), used only if `cfg.scenario.load_HD_map` is true (`hug_sim.py:47-48`). `waymo_base.yaml` has NO `HD_map` block, so a Waymo scenario must keep `load_HD_map: false`, else `cfg.base.HD_map` lookup fails.

---

## 3. Camera-rig template structure (`waymo_camera.yaml` vs `nuscenes_camera.yaml`)

Both files share the identical top-level schema. Parsed by `load_camera_cfg()` (`sim_utils.py:19-35`):

```
cams:
  <CAM_NAME>:
    extrinsics:
      l2c_rot:  [rx,ry,rz]   # lidar->cam rotation, EULER 'XYZ' DEGREES
      l2c_trans:[tx,ty,tz]   # meters
      v2c_rot:  [rx,ry,rz]   # vehicle->cam rotation, EULER 'XYZ' DEGREES
      v2c_trans:[tx,ty,tz]   # meters
    intrinsics:
      H: 450   W: 800        # pixels (int)
      cx, cy                 # principal point (px)
      fovx, fovy             # field of view in DEGREES (converted to rad: /180*pi, sim_utils.py:26-27)
cam_align: [[row1 cam names], [row2 cam names]]   # display tiling
```

- 6 cameras in both: `CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT`.
- The rig is defined by per-camera **`v2c` (vehicle→camera) and `l2c` (lidar→camera) extrinsics** (Euler XYZ degrees + translation) plus **intrinsics** (`H,W,cx,cy,fovx,fovy`). `load_camera_cfg` builds `v2c`/`l2c` 4×4 matrices via `rt2pose(...degrees=True)` and stores `{'intrinsic', 'v2c', 'l2c'}` per cam (`sim_utils.py:22-28`).
- `cam_align` (`waymo:162-166`, `nuscenes:153-157`) lays out the 2×3 video grid; `closed_loop.to_video` hardcodes the same order (`closed_loop.py:22-23`).

### Differences
| Field | `waymo_camera.yaml` | `nuscenes_camera.yaml` |
|---|---|---|
| `intrinsics.fovx/fovy` | **narrower** — e.g. CAM_FRONT `fovx 58.12 / fovy 32.52` (`waymo:100-101`); CAM_BACK `fovx 82.22 / fovy 50.91` (`waymo:24-25`) | **wider** — CAM_FRONT `fovx 65.12 / fovy 39.52` (`nusc:100-101`); CAM_BACK `fovx 90.22 / fovy 58.91` (`nusc:25-26`) (≈ +7° each) |
| `cam_rect` block | **present** — `rot [0,0,0]`, `trans [0,0.3,0]` (`waymo:152-160`) | **ABSENT** |
| extrinsics / `cam_align` | identical values | identical values |

- `cam_rect` is optional: `load_camera_cfg` only applies it `if 'cam_rect' in cfg` (`sim_utils.py:31-33`), else identity. Used in `hug_sim._get_obs` as `c2front = v2front @ inv(v2c) @ cam_rect` (`hug_sim.py:218`). So the Waymo rig nudges the rig up 0.3 m in cam-Y; nuScenes uses identity.
- For Waymo/kitti360, `_get_obs` zeroes out any cam whose name contains `'BACK'` (`hug_sim.py:226-229`) — the back cameras are present in the rig but rendered black.

---

## 4. Debug path (bypasses `launch`/`check_alive`)

`closed_loop.py:147-157`. Normal flow launches the AD subprocess and guards with try/except:
```python
process = launch(ad_path, args.ad_cuda, output)   # :147  spawns `zsh <ad_path> <cuda> <output>` (launch_ad.py:11)
try:
    create_gym_env(cfg, output)                    # :149
    check_alive(process)                           # :150
except Exception as e:
    traceback.print_exc(); process.kill()          # :152-154
```
The **debug path is the commented block at `closed_loop.py:156-157`:**
```python
# # For debug
# create_gym_env(cfg, output)
```
Uncommenting this (and not calling `launch`) runs the env **directly with no AD subprocess and no try/except**, so any exception from `create_gym_env` (scene load, rendering, FIFO, eval) propagates to the top and surfaces a full traceback instead of being swallowed. Caveat: `create_gym_env` itself **blocks** on the named pipes — it does `open(obs_pipe,"wb")` then `open(plan_pipe,"rb")` (`closed_loop.py:58-61`); a FIFO open-for-write blocks until a reader connects. With no AD process there is no pipe consumer, so it hangs at the first `obs_pipe` write unless an external planner is attached.

---

## 5. How the simulator loads the exported scene and steps the ego

### Registration / construction
- Env id `hugsim_env/HUGSim-v0` → `HUGSimEnv`, `max_episode_steps=400` (`sim/hugsim_env/__init__.py:4-8`).
- Created via `gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output)` (`closed_loop.py:32`).

### Scene loading in `HUGSimEnv.__init__` (`hug_sim.py:33-156`)
1. `plan_list` realcar paths prefixed with `cfg.base.realcar_path` (`:37-38`).
2. Ground model from **`cfg.model_path/ground_param.pkl`** → `pickle.load` → `(cam_poses: np.ndarray, cam_heights: float, commands: list)`, then densified via `dense_cam_poses` (`:41-45`). `cam_poses` are 4×4 c2w; `dense_cam_poses` interpolates midpoints when consecutive cam translations differ >0.1 m, repeated 5× (`sim_utils.py:73-98`).
3. Optional HD map (`cfg.scenario.load_HD_map`) → `UnifiedMap(cfg.base.HD_map.path, .version, scene_name)` (`:47-48`).
4. Kinematics: `cfg.kinematic` → dict; `min/max_steer` converted deg→rad; seeds `start_vr` (from `cfg.scenario.start_euler` deg→rad), `start_vab` (`start_ab`), `start_velo`, `start_steer` (`:52-58`).
5. Background gaussians: `GaussianModel(cfg.model.sh_degree, affine=cfg.affine)` then **`torch.load(cfg.model_path/"scene.pth", weights_only=False)`** → `(model_params, iteration)` → `self.gaussians.restore(model_params, None)` (`:60,69-70`). This consumes `export_scene.py`'s `scene.pth`.
6. Planner: `planner(plan_list, scene_path=cfg.model_path, ...)` (`:67`). For each agent it loads dynamic weights from `args[5]/gs.pth` + `args[5]/wlh.json` (`plan.py:39-54`) and, for `UnicyclePlanner`, `cfg.model_path/unicycle_{uc_id}.pth` (`plan.py:43`).
7. Dynamic gaussians: per `planner.ckpts` id, `ObjModel(sh_degree, feat_mutable=False)` ← `torch.load(planner.ckpts[id])` (`:72-77`).
8. Writes collision/eval point clouds: splits gaussians by `get_full_3D_features` argmax — semantic 0 = ground → `output/ground.ply`; `>1 & !=10` = scene → `output/scene.ply` (`:79-87`). These are re-read at episode end for scoring (`closed_loop.py:101-103`).
9. Cameras: `load_camera_cfg(cfg.camera)` → `self.cam_params, cam_align, self.cam_rect` (`:92`).
10. Ego box template: `ego_verts` 8×3 unit box scaled by `whl = [1.6, 1.5, 3.0]` (W,H,L) (`:94-97`).
11. Action/observation spaces built from kinematics + per-cam `H,W` (`:100-127`).
12. Render config: `render_fn = gaussian_renderer.render`; `render_kwargs = {pc, bg_color, dynamic_gaussians, unicycles:{}}` (`:139-146`). Background collision points = scene gaussians with opacity>0.8 (`:147-151`).

### `reset()` (`hug_sim.py:262-274`)
Resets `vr/vab/velo` to start, `timestamp=0`, computes initial `planning = planner.plan_traj(0, ego_state)`, returns `(obs, info)`.

### `step(action)` — ego kinematics (bicycle model) (`hug_sim.py:276-324`)
- `action = {'acc', 'steer_rate'}` (computed in `closed_loop` from the AD-planned trajectory via `traj2control` → iLQR `plan2control`, `sim_utils.py:53-71`).
- `timestamp += dt` (`dt=0.25` from `kinematic.yaml:9`); re-plan agents (`:277-279`).
- Bicycle update with `L = Lr+Lf` (1.35+1.35=2.7, `kinematic.yaml:6-7`):
```python
velo += acc*dt;  steer += steer_rate*dt          # :283-284
vab[0] += velo*sin(theta)*dt                      # :287  (a / lateral)
vab[1] += velo*cos(theta)*dt                      # :288  (b / forward)
vr[1]  = theta + velo*tan(steer)/L * dt           # :289  (heading/yaw)
```
- Termination conditions (`:291-317`): background collision (`bg_collision_det`, reward −100), foreground collision (`fg_collision_det` polygon intersection, −100), `route_completion dist>10` "Far from preset trajectory" (−50), `rc>=1` "Complete" (+1000).
- Returns `(obs, reward, terminated, False, info)`; `info['rc']`, `info['collision']` set (`:321-322`).

### Observation rendering (`_get_obs`, `hug_sim.py:213-239`)
For each cam: `c2front = v2front @ inv(v2c) @ cam_rect`; `c2w = self.ego @ c2front`; `create_cam(intrinsic, c2w)` (builds a `scene.cameras.Camera` with K from fov2focal, `sim_utils.py:43-51`); `render_fn(...)` → `render` dict with `render` (RGB), `feats` (semantic argmax), `depth`. Waymo/kitti360 BACK cams zeroed (`:226-229`). Returns `{'rgb','semantic','depth'}` dicts keyed by cam name.

### The closed loop (`create_gym_env`, `closed_loop.py:30-105`)
1. `env.reset()`; create FIFOs `output/obs_pipe`, `output/plan_pipe` (`:40-46`).
2. Per step: write `pickle.dumps((obs, info))` to `obs_pipe`, read `plan_traj` from `plan_pipe` (`:58-61`). The external AD process consumes obs and returns a planned trajectory.
3. `plan_traj` (lidar coords, x-right/y-forward) → `traj2control` → `{acc, steer_rate}` → `env.step` (`:64-67`). `None` plan ⇒ done ("AD Side Crushed", `:71-72`).
4. Loop ends on `terminated/truncated or cnt>400` (`:69`).
5. Outputs to `output/`: `data.pkl` (frames: timestamp, ego_box, obj_boxes, planned global traj @0.5 s, collision, rc — `:77-95`), `video.mp4` (2×3 tiled, fps=4, `:19-27,97`), `infos.pkl` (`:98-99`), `eval.json` from `hugsim_evaluate([save_data], ground_xyz, scene_xyz)` reading back `ground.ply`/`scene.ply` (`:101-105`).

### Units / coordinate notes
- `ego_box` (`hug_sim.py:199-200`): `[vt[2], -vt[0], -vt[1], whl[0]=1.6 (W), whl[2]=3.0 (L), whl[1]=1.5 (H), -vr[1] (yaw)]` — note world→IMU axis remap (z→x, −x→y, −y→z).
- `obj_boxes` (`:202-211`): `[z, -x, -y, w, l, h, -yaw-π/2]` per agent.
- `start_euler`/`min_steer`/`max_steer` are in **degrees** (converted in init); `dt=0.25 s`; `max_speed: 0.5`, `fric: 0.2` (`kinematic.yaml`).

### Files the exported scene dir MUST contain for the sim to load (consumed paths)
- `cfg.yaml` (`closed_loop.py:132`) — supplies `model.*`, `affine`, `data_type`, `model_path`.
- `scene.pth` (`hug_sim.py:69`).
- `ground_param.pkl` (`hug_sim.py:41`).
- `unicycle_{uc_id}.pth` only if a `UnicyclePlanner` agent is in `plan_list` (`plan.py:43`).
- `meta_data.json` is exported but is consumed by the **offline** `render.py`/`Scene` HUGSIM loader (`scene/__init__.py:18-20,61`), not directly by the closed-loop `HUGSimEnv`. `dynamic_{id}.pth` from export is likewise used by the offline `Scene`, not the live planner (which uses realcar `gs.pth`) — flagged in §1 as the one ambiguity to confirm at runtime.