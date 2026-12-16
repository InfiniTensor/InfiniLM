set -ex
export PYBIND11_INCLUDE=/usr/local/lib/python3.12/dist-packages/pybind11/include PYTHON_INCLUDE_DIR=/usr/include/python3.12
P=/tmp/asr61
export INFINI_ROOT=$P CUDA_HOME=/usr/local/cuda XMAKE_ROOT=y INFINILM_CXX11_ABI=0
export PATH=/root/.local/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=$P/lib:$LD_LIBRARY_PATH PYTHONPATH=$P/python
mkdir -p $P
mkdir -p $P/python
cp -r /home/wuwei/temp/infini61-main/python/flash* $P/python/
S=$PWD/third_party/InfiniCore/submodules
A=/home/wuwei/temp/infini40-artifacts/src
mkdir -p $P/lib
cp /home/wuwei/temp/infini61-main/lib/{libtvm_ffi.so,sampling.so} $P/lib/
component(){
 name=$1; shift
 cmake -S "$S/$name" -B $P/$name -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P -DCMAKE_INSTALL_LIBDIR=lib -DWITH_NVIDIA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 -DCMAKE_CUDA_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 "$@"
 cmake --build $P/$name -j 20
 cmake --install $P/$name
}
component InfiniRT -DWITH_CPU=ON
component InfiniOps -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$PWD/third_party/json -DINFINI_RT_ROOT=$P -DWITH_CPU=ON -DWITH_TORCH=OFF -DWITH_LINKED=ON -DAUTO_DETECT_DEVICES=OFF -DAUTO_DETECT_BACKENDS=OFF -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON -DGENERATE_PYTHON_BINDINGS=OFF -DBUILD_NVIDIA_FLASH_INFERENCE=ON -DBUILD_NVIDIA_W4_MARLIN=OFF -DFETCHCONTENT_SOURCE_DIR_CUTLASS=$A/cutlass -DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION=$A/flash-attention -DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS=$A/flash-attention-cutlass -DINFINI_OPS_OPS=$S/InfiniOps/scripts/configs/infiniops_ops_nvidia_dense_sampling_torch_free_no_marlin.json -DPython_EXECUTABLE=$(which python)
component InfiniCCL -DWITH_NCCL=ON -DWITH_OMPI=OFF -DWITH_MPICH=OFF -DWITH_MCCL=OFF -DWITH_CNCL=OFF
xmake f -y -m release --cxx11-abi=0
xmake build -j 18 infinilm_runtime
python -m pip install --target $P/python . --no-deps --no-build-isolation
