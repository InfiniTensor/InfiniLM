#pragma once
#include "models/llama/llama_for_causal_lm.hpp"
#include "models/qwen3/qwen3_for_causal_lm.hpp"

namespace infinilm::v2 {
// Decode heads have a fixed row count; prefill heads do not. Capture the
// transformer up to the final norm and project only the live last-token rows.
class PrefillBody {
    using Tensor = runtime::Tensor;
    Tensor minus_one_;
    std::function<Tensor(const InfinilmModel::Input &, global_state::ForwardContext &)> body_;
    std::function<Tensor(runtime::Runtime &, const Tensor &)> head_;

    template <typename Model>
    void bind(Model *model) {
        body_ = [model](const auto &in, auto &ctx) { return model->model().forward(in, ctx); };
        head_ = [model](auto &rt, const auto &x) { return model->logits_from_hidden(rt, x); };
    }

public:
    PrefillBody(InfinilmModel &model, runtime::Runtime &rt) {
        if (auto *qwen = dynamic_cast<models::qwen3::Qwen3ForCausalLM *>(&model)) {
            bind(qwen);
        } else if (auto *dense = dynamic_cast<models::llama::LlamaForCausalLM *>(&model)) {
            // Qwen2 and Llama share this concrete dense transformer.
            bind(dense);
        } else {
            throw std::invalid_argument("V2 model has no prefill graph body");
        }
        minus_one_ = Tensor::empty(rt, {1}, runtime::DataType::kInt32);
        int32_t shift = -1;
        rt.memcpyH2D(minus_one_->data(), &shift, sizeof(shift), false);
    }
    Tensor forward(const InfinilmModel::Input &input, global_state::ForwardContext &ctx) const {
        return body_(input, ctx);
    }
    Tensor project(runtime::Runtime &rt, const Tensor &hidden, const Tensor &offsets) const {
        const size_t rows = offsets->numel() - 1, dim = hidden->size(2);
        auto ends = offsets->narrow({{0, 1, rows}});
        auto indices = Tensor::empty(rt, {rows}, ends->dtype());
        auto selected = Tensor::empty(rt, {rows, dim}, hidden->dtype());
        execution::submit<infini::ops::Add>(rt, infini::ops::Add::DefaultConfig(rt.device().type()), ends, minus_one_, indices);
        execution::submit<infini::ops::Embedding>(rt, infini::ops::Embedding::DefaultConfig(rt.device().type()),
                                                  indices, hidden->view({hidden->size(1), dim}), selected);
        return head_(rt, selected->view({1, rows, dim}));
    }
};
} // namespace infinilm::v2
