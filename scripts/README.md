# scripts — run HUGSIM after setup

Operational scripts (run after the env is set up). Environment install is one level up:
`../setup_env.sh` — see `../docs/SETUP.md`.

| Script | Purpose |
|---|---|
| `run_recon.sh` | Reconstruct: `train_ground.py` → `train.py` |
| `run_eval_videos.sh` | Export + render + trajectory videos + loss curve |
| `watch_and_render.sh` | Auto-render each checkpoint as it lands during training |
| `run_inverseform.sh` | Generate sky/semantic masks (only if not reusing ours) |

All reference the HUGSIM repo at `/home/daeen/HUGSIM` by absolute path. Logs default to `../logs/`.
