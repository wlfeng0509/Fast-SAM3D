#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
CONDA_ROOT="${CONDA_ROOT:-/content/miniconda3}"
ENV_PREFIX="${FASTSAM3D_ENV_PREFIX:-$CONDA_ROOT/envs/fastsam3d}"
unset PYTHONPATH

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo 'Run this script on the Linux x86-64 Colab runtime.' >&2
  exit 1
fi

# A GPU must be visible when building the CUDA extensions.
gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
gpu_caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
gpu_major=${gpu_caps%%.*}
if (( gpu_major >= 10 )); then
  echo 'This checkout uses PyTorch 2.5.1 and CUDA 12.1. Select an A100 or another compatible GPU.' >&2
  exit 1
fi
printf 'GPU: %s\n' "$gpu_names"

if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
  # Miniconda checks that its installer filename ends in .sh.
  installer=$(mktemp --suffix=.sh)
  trap 'rm -f -- "$installer"' EXIT
  wget --https-only -O "$installer" \
    https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash "$installer" -b -p "$CONDA_ROOT"
fi

source "$CONDA_ROOT/etc/profile.d/conda.sh"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  conda create --yes --prefix "$ENV_PREFIX" --override-channels --channel conda-forge \
    --format environment-yaml --file environments/default.yml
fi
conda activate "$ENV_PREFIX"
env_python="$CONDA_PREFIX/bin/python"

export CUDA_HOME="$CONDA_PREFIX"
export MAX_JOBS="${MAX_JOBS:-2}"
export PIP_EXTRA_INDEX_URL='https://download.pytorch.org/whl/cu121'
export PIP_FIND_LINKS='https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html'
nvcc --version

"$env_python" -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 xformers==0.0.28.post3
"$env_python" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0), torch.version.cuda)'

"$env_python" -m pip install -e '.[inference]' 'numpy==1.26.4' 'plyfile==1.0.3' \
  huggingface-hub ninja iopath jaxtyping 'rich>=12' \
  'MoGe @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b'

# The inference pipeline selects FlashAttention on these GPUs.
case "$gpu_names" in
  *A100*|*H100*|*H200*)
    "$env_python" -m pip install \
      'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl'
    "$env_python" -c 'import flash_attn'
    ;;
esac

wheel_cache="${FASTSAM3D_WHEEL_CACHE:-}"
if [[ -z "$wheel_cache" && -d /content/drive/MyDrive ]]; then
  wheel_cache=/content/drive/MyDrive/Fast-SAM3D/wheels
fi
if [[ -n "$wheel_cache" ]]; then
  # A wheel filename alone does not identify its Torch or CUDA build.
  build_tag=$("$env_python" - <<'PY'
import os
import platform
import re
import sys

import torch

architectures = os.environ.get("TORCH_CUDA_ARCH_LIST")
if not architectures:
    capabilities = {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
    architectures = "-".join(f"sm{major}{minor}" for major, minor in sorted(capabilities))

libc, libc_version = platform.libc_ver()
tag = f"{sys.implementation.cache_tag}-torch{torch.__version__}-{libc}{libc_version}-{architectures}"
print(re.sub(r"[^A-Za-z0-9.+_-]", "_", tag))
PY
  )
  wheel_cache="$wheel_cache/$build_tag"
fi

install_cuda_extension() (
  local name="$1" repository="$2" revision="$3"
  local requirement="$name @ git+https://github.com/$repository.git@$revision"
  if [[ -z "$wheel_cache" ]]; then
    "$env_python" -m pip install --verbose --no-build-isolation "$requirement"
    return
  fi

  local cache_dir="$wheel_cache/$name-$revision"
  mkdir -p -- "$cache_dir"
  local wheels=("$cache_dir"/"$name"-*.whl)
  if [[ -f "${wheels[0]}" ]]; then
    printf 'Using cached wheel: %s\n' "${wheels[0]}"
    "$env_python" -m pip install --no-deps "${wheels[0]}"
    return
  fi

  local staging
  staging=$(mktemp -d "$cache_dir/.build.XXXXXX")
  trap 'rm -f -- "$staging"/*.whl; rmdir -- "$staging"' EXIT
  "$env_python" -m pip wheel --verbose --no-deps --no-build-isolation \
    --wheel-dir "$staging" "$requirement"
  wheels=("$staging"/"$name"-*.whl)
  "$env_python" -m pip install --no-deps "${wheels[0]}"
  mv -- "${wheels[0]}" "$cache_dir/"
  printf 'Saved %s wheel to %s\n' "$name" "$cache_dir"
)

install_cuda_extension pytorch3d facebookresearch/pytorch3d 75ebeeaea0908c5527e7b1e305fbc7681382db47
install_cuda_extension gsplat nerfstudio-project/gsplat 2323de5905d5e90e035f792fe65bad0fedd413e7

"$env_python" patching/hydra
if ! pip_report=$("$env_python" -m pip check 2>&1); then
  printf '%s\n' "$pip_report" >&2
  # Allow the exact wheel-tag warnings seen for these legacy pins.
  unexpected=$(printf '%s\n' "$pip_report" | sed -E \
    '/^(bitsandbytes 0\.43\.0|bpy 4\.3\.0|decord 0\.6\.0) is not supported on this platform$/d')
  [[ -n "$pip_report" && -z "$unexpected" ]] || exit 1
fi

"$env_python" -c 'from pytorch3d import _C; import gsplat, kaolin, plyfile'
"$env_python" notebook/infer.py --help
printf '\nFast-SAM3D environment ready: %s\n' "$ENV_PREFIX"
