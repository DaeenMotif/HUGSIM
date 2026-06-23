# SETUP — HUGSIM environment (from scratch)

Concrete, copy-paste install for **this machine**. Sets up the pixi env with the CUDA-11.8 build toolchain. Every command has a comment saying what it does; following them in order reproduces a working env from scratch. The two-phase split + toolchain exports exist to avoid the build errors we hit (see the table at the bottom).

> **Fastest path** — one command runs everything below and validates:
> ```bash
> bash /home/daeen/HUGSIM/setup_env.sh /home/daeen/HUGSIM
> ```
> The manual steps below are the *same thing*, broken out so you can see/debug each part.

## 0. Prerequisites
```bash
# pixi is the package/env manager. Check it's installed; install if missing.
pixi --version || curl -fsSL https://pixi.sh/install.sh | bash
# An NVIDIA GPU + driver must be visible (this box: 4x A100).
nvidia-smi
```

## 1. Go to the repo and back up the manifest
```bash
# All pixi commands run from the repo root.
cd /home/daeen/HUGSIM
# Save a pristine copy of pixi.toml — Phase 1 edits it, Phase 2 restores this copy.
cp pixi.toml pixi.toml.orig
```

## 2. Phase 1 — prebuilt deps + CUDA-11.8 toolkit + gcc-11 (no compiling yet)
```bash
# Comment out the "# install from source code" block so this phase pulls ONLY prebuilt
# packages + the conda CUDA-11.8 toolkit + gcc-11. (Compiling now would fail — see table.)
python3 /home/daeen/HUGSIM/comment_toml.py pixi.toml.orig pixi.toml
# Create the environment (downloads + links the prebuilt packages).
pixi install
```

## 3. Point the build at the CUDA-11.8 toolchain  ← the part the earlier errors needed
```bash
# Path to the env pixi just created.
ENV=/home/daeen/HUGSIM/.pixi/envs/default
# Use the env's CUDA-11.8 nvcc/toolkit, NOT the system CUDA 13 (torch here is the cu118 build).
export CUDA_HOME="$ENV"
export PATH="$ENV/bin:$PATH"
# Sanity check: MUST print "release 11.8" (a system nvcc would be 13.x -> compile errors).
nvcc --version | grep release
# Force nvcc to use conda gcc-11 — nvcc 11.8 rejects the system gcc-13 ("unsupported gcc version").
GXX="$ENV/bin/x86_64-conda-linux-gnu-g++"
export CC="${GXX%g++}gcc" CXX="$GXX" CUDAHOSTCXX="$GXX"
export NVCC_PREPEND_FLAGS="-ccbin $GXX"
# Expose the conda toolkit's headers/libs the way torch's build expects
# (it passes -I$CUDA_HOME/include and -L$CUDA_HOME/lib64). Find them, then symlink into CUDA_HOME.
RT_H=$(find "$ENV" -path '*/site-packages/*' -prune -o -name cuda_runtime.h -print | head -1)
LIBCUDART=$(find "$ENV" -path '*/site-packages/*' -prune -o -name 'libcudart.so*' -print | head -1)
export CPATH="$(dirname "$RT_H"):${CPATH:-}"
export LIBRARY_PATH="$(dirname "$LIBCUDART"):${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$(dirname "$LIBCUDART"):${LD_LIBRARY_PATH:-}"
[ -d "$CUDA_HOME/lib64" ] || ln -sfn "$(dirname "$LIBCUDART")" "$CUDA_HOME/lib64"
[ -f "$CUDA_HOME/include/cuda_runtime.h" ] || ln -sfn "$(dirname "$RT_H")"/* "$CUDA_HOME/include/"
# Compile only for the A100 (sm_80). Other GPUs: 8.6 = 3090/A6000, 8.9 = 4090.
export TORCH_CUDA_ARCH_LIST="8.0"
```

## 4. Phase 2 — compile the from-source CUDA extensions
```bash
# Restore the full manifest so pixi now builds gsplat / simple-knn / tinycudann / pytorch3d.
cp pixi.toml.orig pixi.toml
# Compile + install them. Cold cache: ~30-60 min (re-uses cache if already built).
pixi install
```

## 5. (Optional) apex — only if you'll run InverseForm mask generation
```bash
# Builds apex's CUDA/C++ extensions inside data/InverseForm. Non-fatal if it fails.
pixi run install-apex
```

## 6. Validate
```bash
# torch must see CUDA:
pixi run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # -> 2.4.1+cu118 True
# the compiled extensions must import:
pixi run python -c "import gsplat, simple_knn; print('extensions OK')"
```
Both must succeed. From here, run every train/render/sim command inside the env (`pixi run ...` or `pixi shell`).

## Why these exact steps (errors we hit → the fix above)
| Error we hit | Fix embedded above |
|---|---|
| system nvcc is CUDA 13 → torch cu118 extensions won't build | `cuda-toolkit = "11.8.*"` (pixi.toml) + `CUDA_HOME=$ENV`, `PATH` prepend (Step 3) |
| `unsupported gcc version` (system gcc-13 too new for nvcc 11.8) | `gxx = "11.*"` + `NVCC_PREPEND_FLAGS="-ccbin <conda g++>"` (Step 3) |
| conda-forge has no CUDA-11.8 **dev** toolkit | channel `nvidia/label/cuda-11.8.0` (already in pixi.toml) |
| pixi rejected version spec `==11.8.*` | use `11.8.*` (already in pixi.toml) |
| build can't find `cuda_runtime.h` / `libcudart` / `$CUDA_HOME/lib64` | `CPATH`/`LIBRARY_PATH` + lib64/include symlinks (Step 3) |
| compiling during Phase 1 failed before the toolchain was set | two-phase split: prebuilt first, compile after (Steps 2 & 4) |

_One-shot implementation of all of the above: `/home/daeen/HUGSIM/setup_env.sh`._
