# Initial cache for the standalone InfiniOps configure step. Put -D inputs before -C.
if(NOT INFINILM_PLATFORM OR NOT INFINILM_MODELS)
    message(FATAL_ERROR "Set -DINFINILM_PLATFORM=... and -DINFINILM_MODELS='model1;model2' before -C")
endif()
if(NOT Python_EXECUTABLE)
    find_program(Python_EXECUTABLE NAMES python3 python REQUIRED)
endif()
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}")
# Pinned NVIDIA Mul needs the CUDA type specializations in its dispatch unit.
# 7ccd7827 omits caster.cuh. Group Mul with RmsNorm until the header is fixed.
set(mul_header "${CMAKE_SOURCE_DIR}/src/native/cuda/nvidia/ops/mul/kernel.h")
if(INFINILM_PLATFORM STREQUAL "nvidia" AND INFINILM_MODELS MATCHES "(^|;)qwen3(;|$)"
   AND EXISTS "${mul_header}" AND NOT DEFINED ENV{INFINI_OPS_DISPATCH_BATCH_SIZE})
    file(STRINGS "${mul_header}" caster_include REGEX "nvidia/caster[.]cuh")
    if(NOT caster_include)
        set(ENV{INFINI_OPS_DISPATCH_BATCH_SIZE} "12")
        message(STATUS "Using dispatch batch size 12 for the pinned NVIDIA Mul header")
    endif()
endif()
set(profile "${CMAKE_BINARY_DIR}/infinilm_ops.json")
execute_process(
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/infiniops_profile.py"
            --platform "${INFINILM_PLATFORM}" --models ${INFINILM_MODELS} -o "${profile}"
    RESULT_VARIABLE result
)
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "Failed to generate InfiniLM operator profile")
endif()
set(INFINI_OPS_OPS "${profile}" CACHE STRING "InfiniLM operator profile" FORCE)
message(STATUS "InfiniLM operator profile: ${profile}")
