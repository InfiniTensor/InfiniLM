#!/usr/bin/env bash
set -euo pipefail

# The pinned InfiniOps revision already declares MambaSelectiveScan in its
# generated Iluvatar instantiation list, but older snapshots omit the provider
# specialization. Install the small CUDA-compatible specialization before the
# SDK is configured. The file lives in InfiniLM so a fresh checkout can
# reproduce the working Iluvatar build without carrying an untracked submodule
# edit.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
target="$repo_root/third_party/InfiniCore/submodules/InfiniOps/src/native/cuda/iluvatar/ops/mamba_selective_scan"
mkdir -p "$target"
cp "$repo_root/scripts/infiniops/iluvatar_mamba_selective_scan_kernel.h" "$target/kernel.h"
echo "Installed Iluvatar MambaSelectiveScan provider at $target/kernel.h"

conv_target="$repo_root/third_party/InfiniCore/submodules/InfiniOps/src/native/cuda/iluvatar/ops/causal_conv1d"
mkdir -p "$conv_target"
cp "$repo_root/scripts/infiniops/iluvatar_causal_conv1d_kernel.h" "$conv_target/kernel.h"
echo "Installed Iluvatar CausalConv1d provider at $conv_target/kernel.h"
