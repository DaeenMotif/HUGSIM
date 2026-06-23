# CLAUDE.md — HUGSIM project (next phase: closed-loop simulator)

Single project root: **`/home/daeen/HUGSIM`** (everything consolidated here; GitHub-ready, heavy artifacts gitignored). This file is the entry point for the **simulator** phase. Reconstruction is done.

## Read these first (`docs/`)
- **[docs/OVERVIEW.md](docs/OVERVIEW.md)** — layout, env, data conventions, variants, what's inside `models/<v>/`, mask format.
- **[docs/SETUP.md](docs/SETUP.md)** — pixi env install (CUDA-11.8 toolchain), from scratch.
- **[docs/02-data.md](docs/02-data.md)** — convert our scene → `datasets/000`.
- **[docs/03-reconstruct.md](docs/03-reconstruct.md)** — train → export → render.
- **[docs/SIMULATOR.md](docs/SIMULATOR.md)** — how HUGSIM's closed-loop sim works (synthetic agents, planners) + blockers.
- `docs/reference/` — historical recon-reconnaissance notes (for the curious).

## Status
- ✅ Reconstruction complete: variants `base` / `v2` (SH3+semantic) / `v3` (v2+unicycle). v2≈v3 in image quality.
- ✅ **Canonical sim input = `models/000_v3/exports/iter30000`** (v3 = has `unicycle_*.pth`, needed by the sim's `UnicyclePlanner`).
- ⏭️ **NEXT = closed-loop simulator** (this phase).

## Plan for the simulator phase — adopted decisions
See **`docs/OVERVIEW.md` → Losses** for what HUGSIM currently does/doesn't optimize. Two gaps drive the loss changes below: `gt_depth` is loaded every step but **never supervised** (no depth loss), and there is **no sky model/loss** (sky handled only via semantic masks).

1. **Sky model + sky-loss from OmniRe.** Adopt OmniRe's learned environment-map sky model **and its sky loss** in place of HUGSIM's semantic-mask sky handling. OmniRe code lives in **`/home/daeen/Neural_Simulator`** (see its `OMNIRE_*`/`SIMULATOR_*` docs). Goal: clean sky under the novel ego viewpoints the sim drives.
2. **Depth supervision loss.** Add a depth loss using the **already-loaded `gt_depth`** (LiDAR-derived) — currently unpacked but unused. This constrains far-field geometry (directly targets the end-of-clip "frontier" blur) and is needed for trustworthy novel-view renders in the sim.
3. **Unicycle for dynamic objects.** Use the recon unicycle (the v3 export's `unicycle_<id>.pth`) to pose/drive dynamic agents — exactly what HUGSIM's `UnicyclePlanner` consumes, and the reason v3 is the canonical export.
4. **Ego-hood overlay at render.** Composite the real ego-hood onto side-cam (cam_2/3/4/5) renders so hood pixels have no GS artifact, via `data/custom/apply_hood_overlay.py` (uses the **dataset-local** `datasets/<scene>/ego_masks/cam_<c>.png` — self-contained). Wire this into the sim render path too.

## Key files / paths for the sim
- `closed_loop.py` — entry point. For debugging, call `create_gym_env(cfg, output)` directly (bypass the AD-client `launch(...)`/`check_alive`) until the scene loads + steps.
- `configs/sim/*_base.yaml`, `*_camera.yaml`, `kinematic.yaml` — sim configs. **Camera rig template:** `gui/static/data/nuscenes_camera.yaml`.
- `sim/` — gym env (`sim/hugsim_env/envs/hug_sim.py`), planners (`sim/utils/plan.py`, `sim/utils/agent_controller.py` → `UnicyclePlanner` ~line 313).
- Env: run everything via `pixi run …` (env at `.pixi/envs/default`; **never move `.pixi`**).

## ⚠️ Blockers to resolve before traffic renders (from SIMULATOR.md)
- `configs/sim/*_base.yaml` point at the **upstream author's NAS** (`/nas/users/hyzhou/...`): `realcar_path` (the 3DRealCar agent-asset library) is **MISSING** on this box, plus `model_base`/`uniad_path`/etc. Sim agents can't render until these paths are fixed / assets obtained or substituted. **First step:** get our scene loading + the ego stepping in debug mode with **no/minimal traffic** (sidesteps the asset blocker), then tackle agents.

## Working rules
- **Never kill a GPU process** (even our own) without asking; pick low-util GPUs; launch long jobs detached (`nohup setsid … </dev/null >logs/x.log 2>&1 &`).
- Heavy artifacts (`datasets/`, `models/`, `viz/`, `.pixi/`, `logs/*.log`) are **gitignored** — GitHub holds code only.
- `git remote` still points to upstream `hyzhou404/HUGSIM`; repoint at push time.
- (Superseded: the original mission spec at `/home/daeen/CLAUDE.md` used the old pre-consolidation paths — this file + `docs/` are authoritative now.)
