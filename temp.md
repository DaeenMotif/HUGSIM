# HUGSIM consolidation — DONE ✓ (compact)

Everything now lives under **`/home/daeen/HUGSIM`** (single GitHub-ready root). `HUGSimulator/` removed. Env untouched + verified.

## What changed
- **Artifacts moved in** (instant renames): `hugsim_data`→`datasets`, `hugsim_models`→`models` (000→**000_base**), `hugsim_viz`→`viz` (recon→recon_base, render→render_base, compares→`compare/`).
- **Exports folded**: `models/<v>/exports/iter{15000,30000}`; dropped regenerable `*_iter7000` + the broken dir; `hugsim_export` removed.
- **HUGSimulator → HUGSIM**: `setup_env.sh`, `comment_toml.py`, `docs/` (SETUP, 02-data, 03-reconstruct, SIMULATOR, OVERVIEW, reference/), `scripts/`, `logs/`, `temp.md`. (our README → `docs/OVERVIEW.md`; upstream `README.md` kept.)
- **New docs**: `docs/02-data.md`, `docs/03-reconstruct.md`.
- **`.gitignore`**: ignores `.pixi`, `datasets/`, `models/`, `viz/`, `logs/*.log`, `*.pth/pt/ckpt`, `*.mp4`.

## Paths fixed (verified ZERO stale refs in code)
10 `cfg.yaml` (`source_path`→datasets/000, `model_path`→own dir) · 6 `data/custom` scripts · `run_eval_videos`+`watch_and_render` (EXP→`$MODEL/exports/iterN`; also fixed `loss_curve` flags) · `OVERVIEW.md`.

## Verified
- GS code imports (`torch 2.4.1+cu118`, cuda True) — env never moved.
- git ignores `datasets/models/viz/.pixi/logs`; tracked footprint = code only.

## Git (when you want to push)
`HUGSIM/.git` still points to upstream `hyzhou404/HUGSIM`. To push to OUR repo: `git remote set-url origin <our-url>` (or fresh `git init`), then commit + push. `.gitignore` is ready.

### 👉 Your opinion / next
>
