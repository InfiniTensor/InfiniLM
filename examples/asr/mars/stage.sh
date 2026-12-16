#!/usr/bin/env bash
# Run on the host with a fresh, dedicated staging directory inside pepe-dev.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
: "${PEPE_ROOTFS:?Set PEPE_ROOTFS to the pepe-dev rootfs on this host}"
: "${STAGE:?Set STAGE to an unused absolute path inside pepe-dev}"
[[ $STAGE =~ ^/home/[a-zA-Z0-9_/-]+$ ]]
dst=$PEPE_ROOTFS$STAGE
mkdir "$dst"
mkdir "$dst/lm"
tar -C "$repo" --exclude=.git --exclude=build --exclude=.xmake -cf - . | tar -C "$dst/lm" -xf -
patch -d "$dst/lm/third_party/InfiniCore/submodules/InfiniCCL" -p1 < "$here/ccl.patch"
cp "$here/build.sh" "$here/build_check.sh" "$dst/"
pepe-dev "bash $STAGE/build.sh rt"
pepe-dev "bash $STAGE/build_check.sh"
