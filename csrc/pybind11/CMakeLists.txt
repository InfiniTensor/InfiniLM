set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE pybind11_result)
if(pybind11_result EQUAL 0)
    list(PREPEND CMAKE_PREFIX_PATH "${pybind11_cmake_dir}")
endif()
find_package(pybind11 3.0.4 CONFIG REQUIRED)

pybind11_add_module(_infinilm MODULE NO_EXTRAS
    bindings.cc
    runtime/bindings.cc
    runtime/from_list.cc
)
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
