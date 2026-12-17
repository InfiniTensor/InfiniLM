#pragma once

#include "awq.hpp"
#include "base_quantization.hpp"
#if defined(INFINILM_V4_BLOCK_FP8)
#include "block_fp8.hpp"
#endif
#include "compressed_tensors.hpp"
#include "gptq.hpp"
#include "none_quantization.hpp"
#include "quantization_scheme.hpp"
