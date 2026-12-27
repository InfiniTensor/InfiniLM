#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../models_registry.hpp"
#include "request.hpp"
#include "weights.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace infini::ops {
class ClippedSwiglu;
class SinkhornIterations;
class I4Gemv;
class I8Gemv;
} // namespace infini::ops

namespace infinilm::models::deepseek_v4 {
namespace {

using engine::distributed::RankInfo;
using runtime::DataType;
using runtime::Tensor;

std::shared_ptr<config::ModelConfig> configure(std::shared_ptr<config::ModelConfig> cfg) {
    validate_layout(cfg->get_config_json());
    if (cfg->get_dtype() != DataType::kBFloat16 || cfg->get<int64_t>("index_topk") <= 0 || cfg->get<int64_t>("index_topk") > std::numeric_limits<int32_t>::max() / 4) {
        throw std::invalid_argument("DeepSeek V4 requires BF16 activations and a positive index_topk");
    }
    return cfg;
}

template <typename T>
std::vector<T> read(runtime::Runtime &runtime, const Tensor &tensor, DataType type) {
    if (!tensor || tensor->dtype() != type || !tensor->is_contiguous()) {
        throw std::invalid_argument("invalid V4 input tensor");
    }
    std::vector<T> values(tensor->numel());
    if (tensor->device().type() == runtime::Device::Type::kCpu) {
        std::memcpy(values.data(), tensor->data(), tensor->nbytes());
    } else if (tensor->device() == runtime.device()) {
        runtime.memcpyD2H(values.data(), tensor->data(), tensor->nbytes());
        runtime.syncStream();
    } else {
        throw std::invalid_argument("V4 input belongs to another device");
    }
    return values;
}

const nlohmann::json &checked_config(runtime::Runtime &runtime, const std::shared_ptr<config::ModelConfig> &cfg,
                                     const RankInfo &rank, const layers::moe::EPConfig &ep) {
    validate_runtime_construction(cfg, runtime, rank);
    if (runtime.device().type() != runtime::Device::Type::kIluvatar || ep.backend != layers::moe::EPBackend::Disabled) {
        throw std::invalid_argument("DeepSeek V4 requires Iluvatar with TP and no separate EP group");
    }
    return cfg->get_config_json();
}

class Model final : public Weights {
    const RankInfo rank_;
    const std::string json_;
    using Cache = std::unique_ptr<CacheState, decltype(&infinilm_dsv4_release)>;
    mutable Cache cache_{nullptr, infinilm_dsv4_release};
    mutable size_t length_ = 0;
    const Projection i4_projection_;
    const Projection i8_projection_;
    const Activation clipped_swiglu_;
    const Normalize sinkhorn_iterations_;

    struct Step {
        const Model &model;
        runtime::Runtime &runtime;
        Tensor partial;
    };

    static bool lookup(void *owner, const char *key, WeightView *view) noexcept {
        try {
            const auto &weights = static_cast<Step *>(owner)->model.local_weights_;
            auto tensor = weights.at(key).tensor();
            if (!tensor || !tensor->is_contiguous() || tensor->ndim() > 4) {
                return false;
            }
            view->data = tensor->data();
            view->ndim = static_cast<int>(tensor->ndim());
            std::copy(tensor->shape().begin(), tensor->shape().end(), view->shape);
            switch (tensor->dtype()) {
            case DataType::kBFloat16:
                view->dtype = Storage::BF16;
                break;
            case DataType::kFloat32:
                view->dtype = Storage::F32;
                break;
            case DataType::kInt8:
                view->dtype = Storage::I8;
                break;
            case DataType::kInt64:
                view->dtype = Storage::I64;
                break;
            default:
                return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    // Older SDKs may omit individual interfaces or device implementations.
    template <class Op, class Callback, class = void>
    struct OptionalOp {
        static Callback select(runtime::Device::Type) { return nullptr; }
    };

    template <class Op, class Callback>
    struct OptionalOp<Op, Callback, std::void_t<decltype(sizeof(Op))>> {
        static Callback select(runtime::Device::Type device) {
            if (Op::active_implementation_indices(device).empty()) {
                return nullptr;
            }
            return call;
        }

        static bool call(void *owner, void *out, void *input, size_t rows,
                         float eps, int64_t iterations) noexcept {
            auto &runtime = static_cast<Step *>(owner)->runtime;
            auto view = [&](void *ptr) {
                return Tensor::from_blob(ptr, {rows, 4, 4}, DataType::kFloat32, runtime.device());
            };
            try {
                execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly,
                                      Op::DefaultConfig(runtime.device().type()), view(out), view(input), eps, iterations);
                return true;
            } catch (...) {
                return false;
            }
        }

        static bool call(void *owner, void *out, void *gate, void *up,
                         size_t rows, size_t cols, float limit) noexcept {
            auto &runtime = static_cast<Step *>(owner)->runtime;
            auto view = [&](void *ptr) {
                return Tensor::from_blob(ptr, {rows, cols}, DataType::kBFloat16, runtime.device());
            };
            try {
                execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly,
                                      Op::DefaultConfig(runtime.device().type()), view(out), view(gate), view(up), limit);
                return true;
            } catch (...) {
                return false;
            }
        }

        static bool call(void *owner, void *out, void *x, void *weight, void *scale,
                         size_t rows, size_t n, size_t k) noexcept {
            auto &runtime = static_cast<Step *>(owner)->runtime;
            auto view = [&](void *ptr, size_t rows, size_t cols, DataType dtype) {
                return Tensor::from_blob(ptr, {rows, cols}, dtype, runtime.device());
            };
            try {
                execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly,
                                      Op::DefaultConfig(runtime.device().type()),
                                      view(out, rows, n, DataType::kBFloat16),
                                      view(x, rows, k, DataType::kBFloat16),
                                      view(weight, n, std::is_same_v<Op, infini::ops::I4Gemv> ? k / 2 : k, DataType::kInt8),
                                      view(scale, 1, n, DataType::kFloat32));
                return true;
            } catch (...) {
                return false;
            }
        }
    };

    static bool reduce(void *owner) noexcept {
        auto &step = *static_cast<Step *>(owner);
        try {
            if (step.model.rank_.tp_size > 1) {
                engine::distributed::allreduce_(step.runtime, step.partial, step.partial,
                                                infinicclSum, step.model.rank_.comm);
            }
            return true;
        } catch (...) {
            return false;
        }
    }

public:
    Model(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> cfg, const RankInfo &rank,
          backends::AttentionBackend, const layers::moe::EPConfig &ep)
        : Weights(runtime, checked_config(runtime, cfg, rank, ep), rank), rank_(rank), json_(cfg->get_config_json().dump()),
          i4_projection_(OptionalOp<infini::ops::I4Gemv, Projection>::select(runtime.device().type())),
          i8_projection_(OptionalOp<infini::ops::I8Gemv, Projection>::select(runtime.device().type())),
          clipped_swiglu_(OptionalOp<infini::ops::ClippedSwiglu, Activation>::select(runtime.device().type())),
          sinkhorn_iterations_(OptionalOp<infini::ops::SinkhornIterations, Normalize>::select(runtime.device().type())) {
        model_config_ = std::move(cfg);
    }

    void reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &fc,
                     backends::AttentionBackend backend, const RankInfo &) override {
        cache::validate_backend_cache_config(config, backend);
        cache_config_ = config ? config->unique_copy() : nullptr;
        fc.kv_cache_vec.clear();
        cache_.reset();
        length_ = 0;
    }

    Output forward(const Input &input, global_state::ForwardContext &fc) const override {
        auto &runtime = fc.require_runtime();
        if (runtime.device() != rank_.device || runtime.isGraphRecording() || input.sample_all_positions || !input.input_ids || !*input.input_ids || (*input.input_ids)->ndim() != 2 || (*input.input_ids)->size(0) != 1 || (input.past_sequence_lengths && (!*input.past_sequence_lengths || (*input.past_sequence_lengths)->numel() != 1))) {
            throw std::invalid_argument("DeepSeek V4 expects a single eager request");
        }
        const auto vocab = model_config_->get<size_t>("vocab_size");
        const auto width = model_config_->get<size_t>("hidden_size");
        auto limit = std::min(model_config_->get<size_t>("max_position_embeddings"),
                              size_t(std::numeric_limits<int32_t>::max()));
        if (const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config_.get())) {
            if (paged->block_size() && paged->num_blocks() <= limit / paged->block_size()) {
                limit = paged->num_blocks() * paged->block_size();
            }
        } else if (const auto *fixed = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config_.get())) {
            limit = std::min<size_t>(limit, fixed->max_cache_len());
        }
        const auto tokens = read<int64_t>(runtime, *input.input_ids, DataType::kInt64);
        const size_t past = input.past_sequence_lengths
                              ? read<int32_t>(runtime, *input.past_sequence_lengths, DataType::kInt32)[0]
                              : 0;
        if (tokens.empty() || (past && past != length_) || past >= limit || tokens.size() > limit - past || std::any_of(tokens.begin(), tokens.end(), [vocab](int64_t id) { return id < 0 || size_t(id) >= vocab; })) {
            throw std::invalid_argument("DeepSeek V4 requires a contiguous prefix with valid tokens");
        }
        const int32_t length = static_cast<int32_t>(tokens.size());
        const int32_t total = static_cast<int32_t>(past + tokens.size());
        const auto check = [&](const std::optional<Tensor> &tensor, std::vector<int32_t> expected) {
            if (tensor && read<int32_t>(runtime, *tensor, DataType::kInt32) != expected) {
                throw std::invalid_argument("DeepSeek V4 requires single-request sequence metadata");
            }
        };
        check(input.input_offsets, {0, length});
        check(input.total_sequence_lengths, {total});
        check(input.cu_seqlens, {0, total});
        if (input.position_ids) {
            const auto positions = read<int64_t>(runtime, *input.position_ids, DataType::kInt64);
            if (positions.size() != tokens.size()) {
                throw std::invalid_argument("DeepSeek V4 expects one position per token");
            }
            for (size_t i = 0; i < positions.size(); ++i) {
                if (positions[i] != static_cast<int64_t>(past + i)) {
                    throw std::invalid_argument("DeepSeek V4 requires contiguous positions");
                }
            }
        }
        // Split prefills to bound attention and MoE workspace. A failed
        // chunk must leave the caller's last committed prefix untouched.
        // Keep the dense score matrix within the 4K prefill budget
        // even when the request uses more compressed blocks.
        const size_t max_chunk = std::min<size_t>(256, (256 * 4096) / total);
        const auto capacity = std::min(tokens.size(), std::max<size_t>(1, max_chunk));
        auto logits = Tensor::empty(runtime, {1, 1, vocab}, DataType::kBFloat16);
        auto scratch = Tensor::empty(runtime, {capacity, width}, DataType::kFloat32);
        Cache pending(nullptr, infinilm_dsv4_release);
        const CacheState *previous = past ? cache_.get() : nullptr;
        for (size_t offset = 0; offset < tokens.size(); offset += capacity) {
            const auto count = std::min(capacity, tokens.size() - offset);
            const bool last = offset + count == tokens.size();
            Step step{*this, runtime, count == capacity ? scratch : scratch->narrow({{0, 0, count}})};
            Request request{json_.c_str(), static_cast<int>(rank_.device.index()), rank_.tp_rank, rank_.tp_size,
                            runtime.stream(), tokens.data() + offset, static_cast<int64_t>(count),
                            static_cast<int64_t>(past + offset), previous, last ? logits->data() : nullptr,
                            step.partial->data(), &step, lookup, reduce, i4_projection_, i8_projection_, clipped_swiglu_, sinkhorn_iterations_};
            char error[2048]{};
            CacheState *result = nullptr;
            const bool ok = infinilm_dsv4_forward_v8(&request, &result, error, sizeof(error));
            Cache next(result, infinilm_dsv4_release);
            runtime.syncStream();
            if (!ok || !next) {
                throw std::runtime_error(error);
            }
            pending = std::move(next);
            previous = pending.get();
        }
        cache_ = std::move(pending);
        length_ = total;
        return {logits, {}};
    }
};

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(deepseek_v4, Model, configure);

} // namespace
} // namespace infinilm::models::deepseek_v4
