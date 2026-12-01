add_executable(test_rank_barrier rank_barrier_test.cpp
    "${PROJECT_SOURCE_DIR}/csrc/engine/rank_barrier.cpp")
target_link_libraries(test_rank_barrier PRIVATE infinilm_build_options Threads::Threads)
target_include_directories(test_rank_barrier PRIVATE "${PROJECT_SOURCE_DIR}/csrc/engine")
add_test(NAME rank_barrier COMMAND test_rank_barrier)
set_tests_properties(rank_barrier PROPERTIES LABELS host)

add_executable(test_parallel_topology parallel_topology_test.cpp
    "${PROJECT_SOURCE_DIR}/csrc/engine/distributed/dist_config.cpp")
target_link_libraries(test_parallel_topology PRIVATE infinilm_build_options)
add_test(NAME parallel_topology COMMAND test_parallel_topology)
set_tests_properties(parallel_topology PROPERTIES LABELS host)

if(INFINILM_BUILD_RUNTIME)
    add_executable(test_tensor_empty_view tensor_empty_view_test.cpp)
    target_link_libraries(test_tensor_empty_view PRIVATE infinilm_runtime)
    add_test(NAME tensor_empty_view COMMAND test_tensor_empty_view)
    set_tests_properties(tensor_empty_view PROPERTIES LABELS host)

    add_executable(test_operator_tuning operator_tuning_test.cpp)
    target_link_libraries(test_operator_tuning PRIVATE infinilm_runtime)
    add_test(NAME operator_tuning COMMAND test_operator_tuning)
    set_tests_properties(operator_tuning PROPERTIES LABELS host)

    add_executable(test_post_load_traversal post_load_traversal_test.cpp)
    target_link_libraries(test_post_load_traversal PRIVATE infinilm_components)
    add_test(NAME post_load_forward_boundary
        COMMAND test_post_load_traversal --forward-boundary-only)
    set_tests_properties(post_load_forward_boundary PROPERTIES LABELS host)
    # Full traversal creates an NVIDIA Runtime; leave execution opt-in on hosts
    # without NVIDIA devices while still building the same production objects.
    if(INFINILM_TEST_NVIDIA)
        add_test(NAME post_load_traversal COMMAND test_post_load_traversal)
        set_tests_properties(post_load_traversal PROPERTIES LABELS nvidia)
    endif()
endif()
