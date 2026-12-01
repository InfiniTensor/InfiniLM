add_library(infinilm_config OBJECT
    config_factory.cpp
    model_config.cpp
    quant_config.cpp
)
target_link_libraries(infinilm_config PUBLIC infinilm_headers)
set_target_properties(infinilm_config PROPERTIES POSITION_INDEPENDENT_CODE ON)
