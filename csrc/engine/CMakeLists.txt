add_library(infinilm_engine OBJECT
    compiler/paged_compiler.cpp
    compiler/static_batching_compiler.cpp
    distributed/communication_group.cpp
    distributed/dist_config.cpp
    distributed/tcp_rendezvous.cpp
    infer_engine.cpp
    rank_barrier.cpp
    rank_worker.cpp
    request_sampling.cpp
)
target_link_libraries(infinilm_engine PUBLIC infinilm_headers)
set_target_properties(infinilm_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
