add_library(infinilm_runtime SHARED
    ../execution/graph/graph.cc
    ../execution/trace/op_trace.cc
    context_impl.cc
    custom_types.cc
    device.cc
    dtype.cc
    io.cc
    memory.cc
    runtime.cc
    tensor/copy.cc
    tensor/tensor.cc
    tensor/view.cc
)
target_link_libraries(infinilm_runtime PUBLIC infinilm_headers)
include("${PROJECT_SOURCE_DIR}/cmake/InfiniLMRuntime.cmake")
infinilm_configure_device_graph(infinilm_runtime)
set_target_properties(infinilm_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(infinilm_runtime PRIVATE "LINKER:--no-undefined")
    if(INFINILM_PREFER_BUNDLED_SDK)
        target_link_options(infinilm_runtime PRIVATE "LINKER:--disable-new-dtags")
    endif()
    set_target_properties(infinilm_runtime PROPERTIES INSTALL_RPATH "$ORIGIN")
elseif(APPLE)
    set_target_properties(infinilm_runtime PROPERTIES INSTALL_RPATH "@loader_path")
endif()
install(TARGETS infinilm_runtime LIBRARY DESTINATION infinilm/_lib
    RUNTIME DESTINATION infinilm/_lib)
