# Accept the same offline header inputs as xmake. Do not cache environment
# defaults across changes to the active Python environment.
if(NOT DEFINED PYBIND11_INCLUDE)
    set(PYBIND11_INCLUDE "$ENV{PYBIND11_INCLUDE}")
endif()
if(PYBIND11_INCLUDE AND NOT DEFINED Python_INCLUDE_DIR AND NOT "$ENV{PYTHON_INCLUDE_DIR}" STREQUAL "")
    set(Python_INCLUDE_DIR "$ENV{PYTHON_INCLUDE_DIR}")
endif()
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

set(_binding_sources
    bindings.cc
    runtime/bindings.cc
    runtime/from_list.cc
)
if(PYBIND11_INCLUDE)
    if(NOT EXISTS "${PYBIND11_INCLUDE}/pybind11/pybind11.h")
        message(FATAL_ERROR "PYBIND11_INCLUDE must contain pybind11/pybind11.h: ${PYBIND11_INCLUDE}")
    endif()
    Python_add_library(_infinilm MODULE WITH_SOABI ${_binding_sources})
    target_include_directories(_infinilm SYSTEM PRIVATE "${PYBIND11_INCLUDE}")
else()
    set(PYBIND11_FINDPYTHON ON)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE pybind11_result)
    if(pybind11_result EQUAL 0)
        list(PREPEND CMAKE_PREFIX_PATH "${pybind11_cmake_dir}")
    endif()
    find_package(pybind11 3.0.4 CONFIG REQUIRED)
    pybind11_add_module(_infinilm MODULE NO_EXTRAS ${_binding_sources})
endif()
# Preserve the previous extension's symbol visibility during migration.
set_target_properties(_infinilm PROPERTIES CXX_VISIBILITY_PRESET default)
target_link_libraries(_infinilm PRIVATE infinilm_components)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(INFINILM_PREFER_BUNDLED_SDK)
        target_link_options(_infinilm PRIVATE "LINKER:--disable-new-dtags")
    endif()
    set_target_properties(_infinilm PROPERTIES INSTALL_RPATH "$ORIGIN/infinilm/_lib")
elseif(APPLE)
    set_target_properties(_infinilm PROPERTIES INSTALL_RPATH "@loader_path/infinilm/_lib")
endif()
install(TARGETS _infinilm LIBRARY DESTINATION . RUNTIME DESTINATION .)
