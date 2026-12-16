#!/usr/bin/env bash
set -euo pipefail
src=${PEPE_ROOTFS:?}${STAGE:?}
py=${ASR_WORK:?}/runtime/python
bin=$src/lm/build/linux/x86_64/release
mkdir -p "$py"
cp -r "$src/lm/python/infinilm" "$py/"
mkdir -p "$py/infinilm/_lib"
cp "$bin"/_infinilm*.so "$py/"
cp "$bin/libinfinilm_runtime.so" "$src"/prefix/lib/lib{infinirt,infiniops,infiniccl}.so "$py/infinilm/_lib/"
sha256sum "$py"/{_infinilm*.so,infinilm/_lib/*.so} > "$ASR_WORK/runtime.sha256"
cp "$src/kv_check.so" "$ASR_WORK/"
