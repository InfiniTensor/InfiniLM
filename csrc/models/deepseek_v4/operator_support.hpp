#pragma once

#include "execution/submit.hpp"
#include <infini/rt.h>

namespace infinilm::models::deepseek_v4 {

inline bool supports_block_fp8(infini::rt::Device::Type type) {
    return execution::has_implementation<infini::ops::BlockQuant>(type)
        && execution::has_implementation<infini::ops::Fp8Gemm>(type)
        && execution::has_implementation<infini::ops::MhcPost>(type)
        && execution::has_implementation<infini::ops::CopyBatch>(type)
        && execution::has_implementation<infini::ops::KvCompressCommitInfinilm>(type);
}

inline bool supports_dynamic_w8a8(infini::rt::Device::Type type) {
    return execution::has_implementation<infini::ops::CompressorMetadata>(type)
        && execution::has_implementation<infini::ops::GroupedMatmulSwigluQuantWeightNz>(type)
        && execution::has_implementation<infini::ops::SparseAttnSharedkv>(type)
        && execution::has_implementation<infini::ops::I8Gemm>(type);
}

inline bool supports_channel_experts(infini::rt::Device::Type type) {
    return execution::has_implementation<infini::ops::QueryNormRopeInfinilm>(type)
        && execution::has_implementation<infini::ops::W8a8ExpertsInfinilm>(type);
}

inline bool supports_quantized_attention(infini::rt::Device::Type type) {
    return execution::has_implementation<infini::ops::FusedMhc>(type)
        && execution::has_implementation<infini::ops::FlashMlaSparseFwd>(type);
}

inline bool supports_dspark(infini::rt::Device::Type type) {
    return execution::has_implementation<infini::ops::DsparkAttention>(type)
        && execution::has_implementation<infini::ops::DsparkFeedForward>(type);
}

} // namespace infinilm::models::deepseek_v4
