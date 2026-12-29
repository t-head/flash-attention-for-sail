#!/usr/bin/env bash
# Build the M890P BF16 D512 inference subset with the active Torch installation.
set -eo pipefail
cd "$(dirname "$0")"
if [[ -z "${PPU_SDK:-}" ]]; then
    if command -v hgcc >/dev/null; then
        PPU_SDK="$(dirname "$(dirname "$(readlink -f "$(command -v hgcc)")")")"
    else
        PPU_SDK=/usr/local/PPU_SDK
    fi
fi
if [[ ! -r "$PPU_SDK/envsetup.sh" ]]; then
    echo "Set PPU_SDK to a PPU SDK containing envsetup.sh" >&2
    exit 1
fi
export PPU_SDK
source "$PPU_SDK/envsetup.sh"
export CUDA_HOME="$PPU_SDK/CUDA_SDK"
export CPATH="$PPU_SDK/include:$PPU_SDK/include/cccl:${CPATH:-}"
export LIBRARY_PATH="$PPU_SDK/lib:${LIBRARY_PATH:-}"
export MAX_JOBS="${MAX_JOBS:-3}"
export FLASH_ATTN_PPU_ARCHS=sm_89
export FLASH_ATTENTION_ENABLE_QSA=FALSE
export FLASH_ATTENTION_DISABLE_BACKWARD=TRUE
export FLASH_ATTENTION_DISABLE_SPLIT=TRUE
export FLASH_ATTENTION_DISABLE_FP16=TRUE
export FLASH_ATTENTION_DISABLE_FP8=TRUE
export FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE
export FLASH_ATTENTION_DISABLE_HDIM64=TRUE
export FLASH_ATTENTION_DISABLE_HDIM96=TRUE
export FLASH_ATTENTION_DISABLE_HDIM128=TRUE
export FLASH_ATTENTION_DISABLE_HDIM192=TRUE
export FLASH_ATTENTION_DISABLE_HDIM256=TRUE
if [[ -z "${FLASH_ATTN_LOCAL_VERSION:-}" ]]; then
    revision="$(git rev-parse --short HEAD 2>/dev/null || echo source)"
    torch_version="$(python -c 'import torch; print(torch.__version__.split("+")[0])')"
    export FLASH_ATTN_LOCAL_VERSION="g$revision.torch$torch_version.d512"
fi
python setup.py bdist_wheel "$@"
