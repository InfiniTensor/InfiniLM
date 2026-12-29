cmake_minimum_required(VERSION 3.18)
project(infinilm_dsv4 LANGUAGES CXX)

# Build with the installed LibTorch ABI, independently of the InfiniRT SDK.
set(TORCH_ROOT "" CACHE PATH "LibTorch root with include/ and lib/")
set(TORCH_CXX11_ABI "0" CACHE STRING "LibTorch _GLIBCXX_USE_CXX11_ABI")
set(COREX_ROOT "/usr/local/corex" CACHE PATH "CoreX installation")
add_library(infinilm_dsv4 SHARED decoder.cpp attention.cpp indexer.cpp moe.cpp)
target_compile_features(infinilm_dsv4 PRIVATE cxx_std_17)
target_compile_definitions(infinilm_dsv4 PRIVATE _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})
target_include_directories(infinilm_dsv4 PRIVATE "${TORCH_ROOT}/include" "${COREX_ROOT}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/json/single_include")
target_link_directories(infinilm_dsv4 PRIVATE "${TORCH_ROOT}/lib" "${COREX_ROOT}/lib64")
target_link_libraries(infinilm_dsv4 PRIVATE torch_cpu "-Wl,--no-as-needed" torch_cuda "-Wl,--as-needed" c10 c10_cuda cudart)
target_link_options(infinilm_dsv4 PRIVATE "-Wl,--no-undefined")
