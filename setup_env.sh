#!/usr/bin/env bash
# HUGSIM pixi environment setup — two-phase, CUDA-11.8 build toolchain.
#
# Why two phases: torch is the cu118 wheel, but this box's system CUDA (13) and gcc (13)
# are too new to compile torch's CUDA extensions. So we (phase 1) install prebuilt deps +
# a conda CUDA-11.8 toolkit + gcc-11, point the build at them, then (phase 2) compile the
# from-source extensions (gsplat / simple-knn / tinycudann / pytorch3d / ...).
#
# Usage:  setup_env.sh [REPO_DIR] [--with-apex]
#   REPO_DIR   target repo containing pixi.toml (default: /home/daeen/HUGSIM)
#   --with-apex  also build apex (only needed by InverseForm; non-fatal)
# Installs into <REPO_DIR>/.pixi/envs/default. Logs to <REPO_DIR>/.setup_logs/.
set -u -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="/home/daeen/HUGSIM"; WITH_APEX=0
for a in "$@"; do case "$a" in --with-apex) WITH_APEX=1;; -*) ;; *) REPO="$a";; esac; done
ENV="$REPO/.pixi/envs/default"
LOG="$REPO/.setup_logs"; mkdir -p "$LOG"
export PATH="$HOME/.pixi/bin:$PATH"
cd "$REPO" || { echo "FATAL: cannot cd $REPO"; exit 1; }
[ -f pixi.toml ] || { echo "FATAL: no pixi.toml in $REPO"; exit 1; }
[ -f pixi.toml.orig ] || cp pixi.toml pixi.toml.orig   # pristine full (phase-2) toml
restore_toml(){ cp -f pixi.toml.orig pixi.toml 2>/dev/null && echo "[restore] full pixi.toml"; }
trap restore_toml EXIT
echo "==== HUGSIM env setup  repo=$REPO  $(date -u +%FT%TZ) ====  pixi $(pixi --version 2>&1)"

echo; echo "==== PHASE 1: prebuilt deps + CUDA-11.8 toolkit + gcc-11 ===="
python3 "$SCRIPT_DIR/comment_toml.py" pixi.toml.orig pixi.toml || { echo "FATAL: toml edit"; exit 1; }
pixi install 2>&1 | tee "$LOG/phase1.log"; [ "${PIPESTATUS[0]}" -ne 0 ] && { echo "FATAL: phase1"; exit 1; }

echo; echo "==== TOOLCHAIN AUTODETECT ===="
NVCC="$ENV/bin/nvcc"; [ -x "$NVCC" ] || { echo "FATAL: nvcc not at $NVCC"; exit 1; }
VER=$("$NVCC" --version | grep -oP 'release \K[0-9.]+' | head -1)
[ "$VER" = "11.8" ] || { echo "FATAL: env nvcc is CUDA $VER, need 11.8"; exit 1; }
export CUDA_HOME="$(dirname "$(dirname "$NVCC")")"
export PATH="$(dirname "$NVCC"):$PATH"
RT_H=$(find "$ENV" -path '*/site-packages/*' -prune -o -name cuda_runtime.h -print 2>/dev/null | head -1); CUDA_INC=$(dirname "$RT_H")
LIBCUDART=$(find "$ENV" -path '*/site-packages/*' -prune -o -name 'libcudart.so*' -print 2>/dev/null | head -1); CUDA_LIB=$(dirname "$LIBCUDART")
export CPATH="$CUDA_INC:${CPATH:-}" LIBRARY_PATH="$CUDA_LIB:${LIBRARY_PATH:-}" LD_LIBRARY_PATH="$CUDA_LIB:${LD_LIBRARY_PATH:-}"
[ -d "$CUDA_HOME/lib64" ] || ln -sfn "$CUDA_LIB" "$CUDA_HOME/lib64" 2>/dev/null || true
[ -f "$CUDA_HOME/include/cuda_runtime.h" ] || { mkdir -p "$CUDA_HOME/include"; ln -sfn "$CUDA_INC"/* "$CUDA_HOME/include/" 2>/dev/null || true; }
GXX=$(ls "$ENV"/bin/*-linux-gnu-g++ 2>/dev/null | head -1); [ -z "$GXX" ] && GXX="$ENV/bin/g++"
GCC="${GXX%g++}gcc"; [ -x "$GCC" ] || GCC="$ENV/bin/gcc"
export CC="$GCC" CXX="$GXX" CUDAHOSTCXX="$GXX" NVCC_PREPEND_FLAGS="-ccbin $GXX"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"   # A100=8.0; change for other GPUs
echo "[tc] CUDA_HOME=$CUDA_HOME  arch=$TORCH_CUDA_ARCH_LIST"; echo "[tc] CXX=$CXX ($("$CXX" --version 2>&1 | head -1))"

echo; echo "==== PHASE 2: compile from-source CUDA extensions ===="
cp -f pixi.toml.orig pixi.toml
pixi install 2>&1 | tee "$LOG/phase2.log"; [ "${PIPESTATUS[0]}" -ne 0 ] && { echo "FATAL: phase2 (see $LOG/phase2.log)"; exit 1; }

if [ "$WITH_APEX" = "1" ]; then
  echo; echo "==== PHASE 3: apex (InverseForm only, non-fatal) ===="
  pixi run install-apex 2>&1 | tee "$LOG/phase3_apex.log"; echo "[phase3] apex exit=${PIPESTATUS[0]}"
fi

echo; echo "==== VALIDATION ===="
pixi run python -c "import torch; print('torch', torch.__version__, 'cuda_avail', torch.cuda.is_available(), 'ndev', torch.cuda.device_count())" 2>&1 | tee "$LOG/validate.log"
pixi run python -c "import gsplat, simple_knn; print('gsplat + simple_knn import OK')" 2>&1 | tee -a "$LOG/validate.log"
echo "==== DONE $(date -u +%FT%TZ)  (env at $ENV) ===="
