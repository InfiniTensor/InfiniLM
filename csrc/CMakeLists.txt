add_library(infinilm_headers INTERFACE)
target_link_libraries(infinilm_headers INTERFACE infinilm_build_options
    InfiniSDK::infiniops InfiniSDK::infiniccl InfiniSDK::infinirt Threads::Threads)
target_include_directories(infinilm_headers SYSTEM INTERFACE
    "${PROJECT_SOURCE_DIR}/third_party/spdlog/include"
    "${PROJECT_SOURCE_DIR}/third_party/json/single_include")

add_subdirectory(runtime)
add_subdirectory(config)
add_subdirectory(layers)
add_subdirectory(models)
add_subdirectory(engine)

# These shared helpers span several source directories.
add_library(infinilm_support OBJECT
    cache/kv_cache.cpp
    cache/mamba_cache.cpp
    debug_utils/hooks.cpp
    weights/weights.cpp
)
target_link_libraries(infinilm_support PUBLIC infinilm_headers)
set_target_properties(infinilm_support PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Include registration-only object files in every consumer.
add_library(infinilm_components INTERFACE)
foreach(component IN ITEMS config layers models engine support)
    target_link_libraries(infinilm_components INTERFACE infinilm_${component})
    target_sources(infinilm_components INTERFACE $<TARGET_OBJECTS:infinilm_${component}>)
endforeach()
target_link_libraries(infinilm_components INTERFACE infinilm_runtime)

if(INFINILM_BUILD_PYTHON)
    add_subdirectory(pybind11)
endif()

include("${PROJECT_SOURCE_DIR}/cmake/InfiniLMSources.cmake")
infinilm_check_source_coverage()
