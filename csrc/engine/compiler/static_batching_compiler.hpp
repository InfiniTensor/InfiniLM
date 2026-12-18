#pragma once

#include "../static_decode_metadata.hpp"
#include "graph_compiler.hpp"

#include <unordered_map>

namespace infinilm::engine {
class StaticBatchingCompiler : public GraphCompiler {
public:
    StaticBatchingCompiler(const std::shared_ptr<InfinilmModel> &model,
                           RankBarrier *barrier,
                           infinilm::runtime::Runtime &runtime,
                           infinilm::global_state::ForwardContext &forward_context);

    void compile() override;

#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    Compiled get_compiled(
        const InfinilmModel::Input &input,
        const infinilm::runtime::Tensor &host_input_offsets = {},
        InfinilmModel::Input *captured_inputs = nullptr) override;
#else
    Compiled get_compiled(const InfinilmModel::Input &input) override;
#endif

private:
    struct TupleHash {
        size_t operator()(const std::tuple<size_t, size_t> &t) const noexcept {
            auto h1 = std::hash<size_t>{}(std::get<0>(t));
            auto h2 = std::hash<size_t>{}(std::get<1>(t));
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    struct CompiledResult {
        InfinilmModel::Input input;
        Compiled compiled;
        StaticDecodeMetadata metadata;
    };

    std::unordered_map<
        std::tuple<size_t, size_t>, // (batch_size, seq_len)
        CompiledResult,
        TupleHash>
        compiled_map_;
};
} // namespace infinilm::engine
