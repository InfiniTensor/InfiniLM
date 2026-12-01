# Device discovery, toolchains and vendor requirements belong to the SDK.
if(NOT INFINI_ROOT OR NOT IS_DIRECTORY "${INFINI_ROOT}")
    message(FATAL_ERROR "Set INFINI_ROOT to one installed InfiniRT/InfiniOps/InfiniCCL prefix")
endif()
file(REAL_PATH "${INFINI_ROOT}" _infinilm_sdk_root BASE_DIRECTORY "${PROJECT_SOURCE_DIR}")
set(INFINILM_SDK_MODE CONFIG CACHE STRING "SDK metadata: CONFIG or explicit LEGACY")
set_property(CACHE INFINILM_SDK_MODE PROPERTY STRINGS CONFIG LEGACY)
if(NOT INFINILM_SDK_MODE MATCHES "^(CONFIG|LEGACY)$")
    message(FATAL_ERROR "INFINILM_SDK_MODE must be CONFIG or LEGACY")
endif()
set(_infinilm_sdk_identity "${_infinilm_sdk_root}|${INFINILM_CXX11_ABI}|${INFINILM_SDK_MODE}")
if(DEFINED _INFINILM_CONFIGURED_SDK AND
   NOT _INFINILM_CONFIGURED_SDK STREQUAL _infinilm_sdk_identity)
    message(FATAL_ERROR
        "SDK prefix, ABI or SDK mode changed. Use a fresh build directory "
        "(-B for CMake, INFINILM_CMAKE_BUILD_DIR for pip).")
endif()

# find_* accepts cached values even with NO_DEFAULT_PATH and NO_CACHE.
set(InfiniSDK_INCLUDE_DIR InfiniSDK_INCLUDE_DIR-NOTFOUND)
find_path(InfiniSDK_INCLUDE_DIR NAMES infini/ops.h
    PATHS "${_infinilm_sdk_root}/include" NO_DEFAULT_PATH NO_CACHE)
set(_infinilm_sdk_libdirs "${_infinilm_sdk_root}/lib" "${_infinilm_sdk_root}/lib64")
if(CMAKE_LIBRARY_ARCHITECTURE)
    list(APPEND _infinilm_sdk_libdirs "${_infinilm_sdk_root}/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
endif()
foreach(component IN ITEMS infiniops infiniccl infinirt)
    set(InfiniSDK_${component}_LIBRARY InfiniSDK_${component}_LIBRARY-NOTFOUND)
    find_library(InfiniSDK_${component}_LIBRARY NAMES ${component}
        PATHS ${_infinilm_sdk_libdirs} NO_DEFAULT_PATH NO_CACHE)
endforeach()
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(InfiniSDK REQUIRED_VARS
    InfiniSDK_INCLUDE_DIR InfiniSDK_infiniops_LIBRARY
    InfiniSDK_infiniccl_LIBRARY InfiniSDK_infinirt_LIBRARY)
# The graph recorder needs the Ops capture handle even without native RT graphs.
foreach(header IN ITEMS infini/rt.h capture_handle.h infiniccl/infiniccl.h)
    if(NOT EXISTS "${InfiniSDK_INCLUDE_DIR}/${header}")
        message(FATAL_ERROR "Incomplete INFINI_ROOT: missing include/${header}")
    endif()
endforeach()

function(_infinilm_import_sdk_component package component)
    if(INFINILM_SDK_MODE STREQUAL "CONFIG")
        if(DEFINED ${package}_DIR AND NOT "${${package}_DIR}" MATCHES "-NOTFOUND$")
            file(REAL_PATH "${${package}_DIR}" _package_dir)
            cmake_path(IS_PREFIX _infinilm_sdk_root "${_package_dir}" NORMALIZE _inside)
            if(NOT _inside)
                message(FATAL_ERROR "${package}_DIR must belong to INFINI_ROOT; use a clean build tree")
            endif()
        endif()
        find_package(${package} CONFIG QUIET PATHS "${_infinilm_sdk_root}" NO_DEFAULT_PATH)
        if(NOT ${package}_FOUND OR NOT TARGET ${package}::${component})
            message(FATAL_ERROR
                "${package} package metadata is missing or unusable in INFINI_ROOT. "
                "Install the SDK's CMake exports. For a legacy prefix without exports, "
                "explicitly set INFINILM_SDK_MODE=LEGACY and supply its public usage requirements.")
        endif()
        get_target_property(_configs ${package}::${component} IMPORTED_CONFIGURATIONS)
        set(_locations "")
        foreach(_config IN ITEMS "" ${_configs})
            set(_property IMPORTED_LOCATION)
            if(_config)
                string(APPEND _property "_${_config}")
            endif()
            get_target_property(_location ${package}::${component} "${_property}")
            if(_location)
                file(REAL_PATH "${_location}" _actual)
                file(REAL_PATH "${InfiniSDK_${component}_LIBRARY}" _expected)
                cmake_path(IS_PREFIX _infinilm_sdk_root "${_actual}" NORMALIZE _library_inside)
                if(NOT _library_inside AND NOT _actual STREQUAL _expected)
                    message(FATAL_ERROR "${package} exports a library outside the selected INFINI_ROOT")
                endif()
                list(APPEND _locations "${_actual}")
            endif()
        endforeach()
        if(NOT _locations)
            message(FATAL_ERROR "${package} does not export an installed ${component} library location")
        endif()
        add_library(InfiniSDK::${component} INTERFACE IMPORTED)
        target_link_libraries(InfiniSDK::${component} INTERFACE ${package}::${component})
    else()
        add_library(InfiniSDK::${component} UNKNOWN IMPORTED)
        set_target_properties(InfiniSDK::${component} PROPERTIES
            IMPORTED_LOCATION "${InfiniSDK_${component}_LIBRARY}")
    endif()
    target_include_directories(InfiniSDK::${component} SYSTEM INTERFACE
        "${InfiniSDK_INCLUDE_DIR}" "${InfiniSDK_INCLUDE_DIR}/infiniccl")
endfunction()

_infinilm_import_sdk_component(InfiniRT infinirt)
_infinilm_import_sdk_component(InfiniOps infiniops)
_infinilm_import_sdk_component(InfiniCCL infiniccl)
include("${CMAKE_CURRENT_LIST_DIR}/InfiniLMToolkits.cmake")

# A host compile/link check, never a device probe or executable run.
function(_infinilm_check_sdk_headers)
    include(CheckCXXSourceCompiles)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_REQUIRED_LIBRARIES InfiniSDK::infiniops InfiniSDK::infiniccl InfiniSDK::infinirt)
    if(NOT INFINILM_CXX11_ABI STREQUAL "")
        set(CMAKE_REQUIRED_DEFINITIONS "-D_GLIBCXX_USE_CXX11_ABI=${INFINILM_CXX11_ABI}")
    endif()
    unset(INFINILM_SDK_HEADERS_COMPILE CACHE)
    check_cxx_source_compiles("#include <infini/rt.h>
#include <infini/ops.h>
#include <infiniccl/infiniccl.h>
int main() { return 0; }" INFINILM_SDK_HEADERS_COMPILE)
    if(NOT INFINILM_SDK_HEADERS_COMPILE)
        message(FATAL_ERROR
            "The selected SDK public headers/dependencies do not compile. "
            "Check its exported targets and vendor environment, or set "
            "INFINILM_TOOLKIT_INCLUDE_DIRS / INFINILM_SDK_EXTRA_LIBRARIES for a legacy SDK. "
            "See CMakeFiles/CMakeError.log or CMakeConfigureLog.yaml.")
    endif()
endfunction()
_infinilm_check_sdk_headers()
set(_INFINILM_CONFIGURED_SDK "${_infinilm_sdk_identity}" CACHE INTERNAL "Configured SDK identity")
message(STATUS "InfiniLM consumes SDK ${_infinilm_sdk_root} (${INFINILM_SDK_MODE})")
