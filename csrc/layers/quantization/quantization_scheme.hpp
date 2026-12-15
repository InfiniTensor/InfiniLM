#pragma once

namespace infinilm::quantization {

enum class QuantScheme {
    NONE,
    COMPRESSED_TENSOR_W8A8I8,
    AWQ_W4A16,
    GPTQ_W4A16,
    BLOCK_FP8,
};

enum class KVQuantAlgo {
    NONE,
    INT8,
};

} // namespace infinilm::quantization
