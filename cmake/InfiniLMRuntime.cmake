# Select a capability through the public RT API, never through a device name.
function(infinilm_configure_device_graph target)
    set(INFINILM_DEVICE_GRAPH AUTO CACHE STRING "Use the SDK device-graph API: AUTO, ON or OFF")
    set_property(CACHE INFINILM_DEVICE_GRAPH PROPERTY STRINGS AUTO ON OFF)
    if(NOT INFINILM_DEVICE_GRAPH MATCHES "^(AUTO|ON|OFF)$")
        message(FATAL_ERROR "INFINILM_DEVICE_GRAPH must be AUTO, ON or OFF")
    endif()
    set(_enabled OFF)
    if(NOT INFINILM_DEVICE_GRAPH STREQUAL "OFF")
        include(CheckCXXSourceCompiles)
        set(CMAKE_CXX_STANDARD 17)
        set(CMAKE_REQUIRED_LIBRARIES InfiniSDK::infinirt)
        if(NOT INFINILM_CXX11_ABI STREQUAL "")
            set(CMAKE_REQUIRED_DEFINITIONS "-D_GLIBCXX_USE_CXX11_ABI=${INFINILM_CXX11_ABI}")
        endif()
        unset(INFINILM_RT_GRAPH_API_COMPILES CACHE)
        check_cxx_source_compiles("#include <infini/rt.h>
namespace rt = infini::rt::runtime;
int main() {
    rt::Stream stream = nullptr;
    rt::Graph graph = nullptr;
    rt::GraphExec exec = nullptr;
    rt::StreamBeginCapture(stream, rt::StreamCaptureMode::kStreamCaptureModeRelaxed);
    rt::StreamEndCapture(stream, &graph);
    rt::GraphInstantiate(&exec, graph);
    rt::GraphLaunch(exec, stream);
    rt::StreamSynchronize(stream);
    rt::GraphExecDestroy(exec);
    rt::GraphDestroy(graph);
    return 0;
}" INFINILM_RT_GRAPH_API_COMPILES)
        if(INFINILM_RT_GRAPH_API_COMPILES)
            set(_enabled ON)
        elseif(INFINILM_DEVICE_GRAPH STREQUAL "ON")
            message(FATAL_ERROR "INFINILM_DEVICE_GRAPH=ON requires the SDK public graph API")
        endif()
    endif()
    if(_enabled)
        target_compile_definitions(${target} PRIVATE USE_INFINIRT_GRAPH)
    endif()
    message(STATUS "InfiniLM device graph: ${_enabled} (${INFINILM_DEVICE_GRAPH})")
endfunction()
