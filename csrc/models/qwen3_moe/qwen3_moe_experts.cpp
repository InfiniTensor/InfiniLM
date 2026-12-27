#include "qwen3_moe_experts.hpp"

#include "../../config/model_config.hpp"
#include "../../global_state/global_state.hpp"
#include "infinicore/ops.hpp"
#include "infinicore/ops/distributed/allreduce.hpp"
#include "infinicore/ops/moe_argsort_bincount.hpp"
#include "infinicore/ops/moe_expand_input.hpp"
#include "infinicore/ops/moe_silu_and_mul_quant.hpp"
#include "infinicore/ops/moe_sum_vendor.hpp"
#include "infinicore/ops/w8a8_group_gemm.hpp"

#ifdef INFINILM_IVCORE11_W2_DECODE
#include "infinicore/graph/graph.hpp"
#endif

#include <optional>
#include <string>

namespace infinilm::models::qwen3_moe {

#ifdef INFINILM_IVCORE11_W2_DECODE
int w8a8_decode_down(void *out, const void *x, const void *w, const void *sx, const void *sw,
                     const void *sorted, const void *ids, size_t rows, void *stream);
#ifdef INFINILM_IVCORE11_GATE_DECODE
int w8a8_decode_gate(void *out, const void *x, const void *w, const void *sx, const void *sw,
                     const void *sorted, const void *ids, size_t rows, void *stream);
#endif
#endif

Qwen3MoeExperts::Qwen3MoeExperts(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                 const infinicore::Device &device, bool w8a8) {
    const auto &dtype = model_config->get_dtype();
    const auto &rank_info = infinilm::global_state::get_tensor_model_parallel_rank_info();
    const int tp_rank = rank_info.tp_rank;
    tp_size_ = rank_info.tp_size;
    communicator_ = rank_info.comm;

    num_experts_ = model_config->get<size_t>("num_experts");
    num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
    hidden_size_ = model_config->get<size_t>("hidden_size");
    const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");

    ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
    ASSERT(intermediate_size % static_cast<size_t>(tp_size_) == 0);
    intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(tp_size_);

    if (w8a8) {
        init_w8a8(device, tp_rank);
        return;
    }

    INFINICORE_NN_PARAMETER_INIT(w1, ({num_experts_, 2 * intermediate_size_per_partition_, hidden_size_}, dtype, device));
    INFINICORE_NN_PARAMETER_INIT(w2, ({num_experts_, hidden_size_, intermediate_size_per_partition_}, dtype, device));

    for (size_t expert = 0; expert < num_experts_; ++expert) {
        auto gate_weight = w1_
                               ->narrow({{0, expert, 1}, {1, 0, intermediate_size_per_partition_}})
                               ->squeeze(0);
        auto up_weight = w1_
                             ->narrow({{0, expert, 1}, {1, intermediate_size_per_partition_, intermediate_size_per_partition_}})
                             ->squeeze(0);
        auto down_weight = w2_
                               ->narrow({{0, expert, 1}})
                               ->squeeze(0);

        const std::string prefix = std::to_string(expert) + ".";
        this->register_parameter(
            prefix + "gate_proj.weight",
            infinicore::nn::Parameter(gate_weight, 0, tp_rank, tp_size_));
        this->register_parameter(
            prefix + "up_proj.weight",
            infinicore::nn::Parameter(up_weight, 0, tp_rank, tp_size_));
        this->register_parameter(
            prefix + "down_proj.weight",
            infinicore::nn::Parameter(down_weight, 1, tp_rank, tp_size_));
    }
}

void Qwen3MoeExperts::init_w8a8(const infinicore::Device &device, int tp_rank) {
    using namespace infinicore;
    const size_t width = intermediate_size_per_partition_;
    // Pad each half separately: grouped INT8 GEMM requires K aligned to 64.
    // Only the unpadded views participate in TP slicing and checkpoint loads.
    const size_t padded = (width + 63) / 64 * 64;
    // Keep the checkpoint's NN layout for both GEMM and GEMV. Only register
    // named views so each expert loads directly into the packed allocation.
    w1_ = nn::Parameter(Tensor::zeros({num_experts_, hidden_size_, 2 * padded}, DataType::I8, device));
    w2_ = nn::Parameter(Tensor::zeros({num_experts_, padded, hidden_size_}, DataType::I8, device));
    w1_scale_ = Tensor::zeros({num_experts_, 2 * padded, 1}, DataType::F32, device);
    w2_scale_ = Tensor::empty({num_experts_, hidden_size_, 1}, DataType::F32, device);

#ifdef INFINILM_IVCORE11_GATE_DECODE
    if (device.getType() == Device::Type::ILUVATAR && num_experts_per_tok_ == 8) {
        constexpr int32_t order[] = {0, 1, 2, 3, 4, 5, 6, 7};
        decode_order_ = Tensor::empty({num_experts_per_tok_}, DataType::I32, device);
        context::memcpyH2D(decode_order_->data(), order, sizeof(order), false);
    }
#endif

    for (size_t e = 0; e < num_experts_; ++e) {
        const std::string prefix = std::to_string(e) + ".";
        const auto register_column = [&](const std::string &name, size_t start) {
            auto w = w1_->narrow({{0, e, 1}, {2, start, width}})->squeeze(0);
            auto s = w1_scale_->narrow({{0, e, 1}, {1, start, width}})->squeeze(0);
            register_parameter(prefix + name + ".weight", nn::Parameter(w, 1, tp_rank, tp_size_));
            register_parameter(prefix + name + ".weight_scale", nn::Parameter(s, 0, tp_rank, tp_size_));
        };
        register_column("gate_proj", 0);
        register_column("up_proj", padded);
        auto w = w2_->narrow({{0, e, 1}, {1, 0, width}})->squeeze(0);
        auto s = w2_scale_->narrow({{0, e, 1}})->squeeze(0);
        register_parameter(prefix + "down_proj.weight", nn::Parameter(w, 0, tp_rank, tp_size_));
        register_parameter(prefix + "down_proj.weight_scale", nn::Parameter(s));
    }
}

infinicore::Tensor Qwen3MoeExperts::forward_w8a8(const infinicore::Tensor &hidden_states,
                                                 const infinicore::Tensor &top_k_index,
                                                 const infinicore::Tensor &top_k_weights) const {
    using namespace infinicore;
    const auto device = hidden_states->device();
    const auto dtype = hidden_states->dtype();
    const size_t tokens = hidden_states->size(0);
    const size_t width = w2_->size(1);
    const size_t rows = tokens * num_experts_per_tok_;
    // GEMV can change greedy outputs during prefill. Keep device-side expert
    // counts for batched decode, where a host copy would break graph capture.
    const auto &lengths = global_state::get_forward_context().attn_metadata.total_sequence_lengths;
    const bool decode_batch = lengths && lengths.value()->numel() == tokens;
    const bool use_gemv = tokens == 1
                       || (decode_batch && dtype == DataType::BF16 && width == 128 && rows > 0 && rows <= 2048);
#ifdef INFINILM_IVCORE11_W2_DECODE
    // Both projections use a stride of 128 per group of 96 live channels.
    const bool fast_decode = use_gemv && (tokens == 1 || tokens == 2) && num_experts_per_tok_ == 8
                          && device.getType() == Device::Type::ILUVATAR && dtype == DataType::BF16
                          && tp_size_ == 16 && num_experts_ == 128 && hidden_size_ == 4096
                          && intermediate_size_per_partition_ == 96 && width == 128
                          && top_k_index->dtype() == DataType::I32 && top_k_index->is_contiguous()
                          && top_k_index->numel() == rows && top_k_index->device() == device;
#endif
    Tensor counts, sorted, inverse;
#ifdef INFINILM_IVCORE11_GATE_DECODE
    if (fast_decode && tokens == 1) {
        // Both decode kernels index experts by route. No histogram or
        // permutation is needed when every route shares the same input.
        sorted = inverse = decode_order_;
    } else
#endif
    {
        counts = Tensor::empty({num_experts_}, DataType::I32, device);
        sorted = Tensor::empty({rows}, DataType::I32, device);
        inverse = Tensor::empty({rows}, DataType::I32, device);
        op::moe_argsort_bincount_with_inv_pos_(counts, sorted, inverse, top_k_index, num_experts_);
    }

    auto x = Tensor::empty({rows, hidden_size_}, DataType::I8, device);
    auto scales = Tensor::empty({rows, 1}, DataType::F32, device);
    op::moe_expand_input_with_inv_pos_(x, scales, hidden_states, inverse, num_experts_per_tok_, 128, 1);
#ifdef INFINILM_IVCORE11_W2_DECODE
    using Projection = decltype(&w8a8_decode_down);
    auto decode_project = [&](Projection fn, const Tensor &out, const Tensor &input,
                              const Tensor &weight, const Tensor &sw) {
        struct DecodeProjection final : graph::GraphOperator {
            Projection project;
            mutable Tensor out;
            Tensor x, weight, sx, sw, order, ids;

            DecodeProjection(Projection fn, const Tensor &y, const Tensor &a, const Tensor &w, const Tensor &as,
                             const Tensor &ws, const Tensor &sorted, const Tensor &index)
                : project(fn), out(y), x(a), weight(w), sx(as), sw(ws), order(sorted), ids(index) {}

            void run() const override {
                const int status = project(out->data(), x->data(), weight->data(), sx->data(), sw->data(),
                                           order->data(), ids->data(), x->size(0), context::getStream());
                ASSERT(status == 0);
            }
        };
        if (context::isGraphRecording()) {
            context::addGraphOperator(
                std::make_shared<DecodeProjection>(fn, out, input, weight, scales, sw, sorted, top_k_index));
        } else {
            DecodeProjection(fn, out, input, weight, scales, sw, sorted, top_k_index).run();
        }
    };
#endif
    auto gate_up = Tensor::empty({rows, 2 * width}, dtype, device);
#ifdef INFINILM_IVCORE11_GATE_DECODE
    if (fast_decode && tokens == 1) {
        decode_project(w8a8_decode_gate, gate_up, x, w1_, w1_scale_);
    } else
#endif
    {
        op::w8a8_group_gemm_(gate_up, x, w1_, scales, w1_scale_, counts, std::nullopt, std::nullopt, false, use_gemv);
    }

    auto act = Tensor::empty({rows, width}, DataType::I8, device);
    op::moe_silu_and_mul_quant_(act, scales, gate_up, 1);
    auto down = Tensor::empty({rows, hidden_size_}, dtype, device);
#ifdef INFINILM_IVCORE11_W2_DECODE
    if (fast_decode) {
        decode_project(w8a8_decode_down, down, act, w2_, w2_scale_);
    } else
#endif
    {
        op::w8a8_group_gemm_(down, act, w2_, scales, w2_scale_, counts, sorted, std::nullopt, false, use_gemv);
    }
    auto output = Tensor::empty({tokens, hidden_size_}, dtype, device);
    op::moe_sum_vendor_(output, down->view({tokens, num_experts_per_tok_, hidden_size_}), top_k_weights);
    return output;
}

infinicore::Tensor Qwen3MoeExperts::forward(const infinicore::Tensor &hidden_states,
                                            const infinicore::Tensor &top_k_index,
                                            const infinicore::Tensor &top_k_weights) const {
    ASSERT(hidden_states->ndim() == 2);
    ASSERT(top_k_index->ndim() == 2 && top_k_weights->ndim() == 2);

    auto output = w1_->dtype() == infinicore::DataType::I8
                    ? forward_w8a8(hidden_states, top_k_index, top_k_weights)
                    : infinicore::op::fused_moe(hidden_states, top_k_index, top_k_weights, w1_, w2_, std::nullopt, std::nullopt,
                                                infinicore::op::FusedMoeActivation::Swiglu);
    if (tp_size_ > 1 && communicator_ != nullptr) {
        infinicore::op::distributed::allreduce_(output, output, INFINICCL_SUM, communicator_);
    }
    return output;
}

} // namespace infinilm::models::qwen3_moe
