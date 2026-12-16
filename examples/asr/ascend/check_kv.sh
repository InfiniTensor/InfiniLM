#!/usr/bin/env bash
set -eo pipefail
N=$(cd "$(dirname "$0")/../../.." && pwd)
C=$N/third_party/InfiniCore
O=$C/submodules/InfiniOps
E=$N/examples/asr
cd "${BUILD_DIR:?}"
flags=$(grep '^  INCLUDES' ops/build.ninja|tail -1|cut -d= -f2-)
g++ -std=c++17 -DNDEBUG -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=0 -DWITH_ASCEND=1 -DINFINIOPS_ASCEND_CUSTOM_PAGED_ATTENTION=1 -I$O/build/build_ascend_custom/include/no_workspace_kernel $flags -I$INFINI_ROOT/include -I$ASCEND_HOME_PATH/include -I$O/src -I$C/submodules/InfiniRT/src -I$N/third_party/json/include -I$O/include -L$INFINI_ROOT/lib -L$ASCEND_HOME_PATH/lib64 $E/ascend/kv_check.cpp $O/build/build_ascend_custom/lib/libno_workspace_kernel.a -linfiniops -linfinirt -lascendcl -lopapi -o asr_kv.so
for mode in 0 1; do
    INFINIOPS_ASCEND_ASR_FAI=$mode python "$E/ascend/kv_check.py" ./asr_kv.so
done
