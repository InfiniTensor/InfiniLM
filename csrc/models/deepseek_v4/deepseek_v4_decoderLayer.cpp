#include "deepseek_v4_decoderLayer.hpp"

#include "deepseek_v4_runtime.hpp"

#include "infinicore/ops/add.hpp"
#include "infinicore/ops/cat.hpp"
#include "infinicore/ops/embedding.hpp"
#include "infinicore/ops/random_sample.hpp"

#include <cstring>
#include <stdexcept>

namespace infinilm::models::deepseek_v4 {

DeepseekV4MarkovHead::DeepseekV4MarkovHead(size_t vocab_size,
                                           const infinicore::DataType &dtype,
                                           const infinicore::Device &device) {
    INFINICORE_NN_MODULE_INIT(markov_w1, 256, vocab_size, false, dtype, device);
    INFINICORE_NN_MODULE_INIT(markov_w2, 256, vocab_size, false, dtype, device);
}

DeepseekV4ConfidenceHead::DeepseekV4ConfidenceHead(size_t in_features,
                                                   const infinicore::DataType &dtype,
                                                   const infinicore::Device &device) {
    INFINICORE_NN_MODULE_INIT(proj, in_features, 1, false, dtype, device);
}

infinicore::Tensor DeepseekV4MarkovHead::embed(int64_t token) const {
    const auto weight = markov_w1_->weight();
    const auto device = weight->device();
    const size_t rank = weight->size(1);
    auto ids = infinicore::Tensor::empty({size_t{1}}, infinicore::DataType::I64, infinicore::Device::cpu());
    std::memcpy(ids->data(), &token, sizeof(token));
    ids = ids->to(device);
    auto out = infinicore::Tensor::empty({size_t{1}, rank}, weight->dtype(), device);
    infinicore::op::embedding_(out, ids, weight);
    return out;
}

infinicore::Tensor DeepseekV4MarkovHead::embed_tensor(const infinicore::Tensor &ids) const {
    const auto weight = markov_w1_->weight();
    const size_t rank = weight->size(1);
    auto out = infinicore::Tensor::empty({ids->numel(), rank}, weight->dtype(), weight->device());
    infinicore::op::embedding_(out, ids->contiguous(), weight);
    return out;
}

infinicore::Tensor DeepseekV4MarkovHead::bias(const infinicore::Tensor &embed) const {
    auto input = embed->contiguous();
    return markov_w2_->forward(input);
}

infinicore::Tensor DeepseekV4ConfidenceHead::score(const infinicore::Tensor &hidden,
                                                   const infinicore::Tensor &embed) const {
    auto features = infinicore::op::cat({hidden->contiguous(), embed->contiguous()}, 1);
    return proj_->forward(features);
}

DeepseekV4DecoderLayer::DeepseekV4DecoderLayer(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                               const infinicore::Device &device,
                                               int compress_ratio,
                                               bool has_tid2eid,
                                               bool has_gate_bias,
                                               size_t layer_idx,
                                               MtpKind mtp_kind) {
    const auto &dtype = model_config->get_dtype();
    const size_t hidden = model_config->get<size_t>("hidden_size");
    const size_t vocab = model_config->get<size_t>("vocab_size");
    const int hc_mult = model_config->get<int>("hc_mult");
    const double eps = model_config->get<double>("rms_norm_eps");
    hc_mult_ = hc_mult;
    rms_eps_ = eps;
    hc_eps_ = model_config->get<double>("hc_eps");
    sinkhorn_iters_ = model_config->get<int>("hc_sinkhorn_iters");
    const size_t mix_hc = static_cast<size_t>((2 + hc_mult) * hc_mult);
    const size_t hc_dim = static_cast<size_t>(hc_mult) * hidden;

    INFINICORE_NN_MODULE_INIT(attn, model_config, device, compress_ratio, layer_idx);
    INFINICORE_NN_MODULE_INIT(ffn, model_config, device, has_tid2eid, has_gate_bias);
    INFINICORE_NN_MODULE_INIT(attn_norm, hidden, eps, dtype, device);
    INFINICORE_NN_MODULE_INIT(ffn_norm, hidden, eps, dtype, device);
    INFINICORE_NN_PARAMETER_INIT(hc_attn_fn, ({mix_hc, hc_dim}, infinicore::DataType::F32, device));
    INFINICORE_NN_PARAMETER_INIT(hc_attn_base, ({mix_hc}, infinicore::DataType::F32, device));
    INFINICORE_NN_PARAMETER_INIT(hc_attn_scale, ({size_t{3}}, infinicore::DataType::F32, device));
    INFINICORE_NN_PARAMETER_INIT(hc_ffn_fn, ({mix_hc, hc_dim}, infinicore::DataType::F32, device));
    INFINICORE_NN_PARAMETER_INIT(hc_ffn_base, ({mix_hc}, infinicore::DataType::F32, device));
    INFINICORE_NN_PARAMETER_INIT(hc_ffn_scale, ({size_t{3}}, infinicore::DataType::F32, device));

    if (mtp_kind == MtpKind::MainProj) {
        INFINICORE_NN_MODULE_INIT(main_proj, hidden * 3, hidden, false, dtype, device);
        INFINICORE_NN_MODULE_INIT(main_norm, hidden, eps, dtype, device);
    } else if (mtp_kind == MtpKind::Markov) {
        INFINICORE_NN_MODULE_INIT(markov_head, vocab, dtype, device);
        INFINICORE_NN_MODULE_INIT(confidence_head, hidden + 256, dtype, device);
        INFINICORE_NN_MODULE_INIT(norm, hidden, eps, dtype, device);
        INFINICORE_NN_PARAMETER_INIT(hc_head_fn, ({static_cast<size_t>(hc_mult), hc_dim}, infinicore::DataType::F32, device));
        INFINICORE_NN_PARAMETER_INIT(hc_head_base, ({static_cast<size_t>(hc_mult)}, infinicore::DataType::F32, device));
        INFINICORE_NN_PARAMETER_INIT(hc_head_scale, ({size_t{1}}, infinicore::DataType::F32, device));
    }
}

void DeepseekV4DecoderLayer::ingest_expert(size_t expert_id,
                                           const std::string &proj,
                                           bool is_scale,
                                           const infinicore::Tensor &tensor) {
    ffn_->ingest_expert(expert_id, proj, is_scale, tensor);
}

infinicore::Tensor DeepseekV4DecoderLayer::combine_main(infinicore::Tensor hidden) const {
    if (!main_proj_ || !main_norm_) {
        throw std::runtime_error("deepseek_v4 mtp: `main_proj` is only on `mtp.0`");
    }
    auto projected = main_proj_->forward(hidden);
    return main_norm_->forward(projected);
}

void DeepseekV4DecoderLayer::cache_draft_context(const infinicore::Tensor &main_x,
                                                 const std::vector<int64_t> &positions,
                                                 const std::vector<size_t> &req_offsets,
                                                 const std::vector<size_t> &req_slots,
                                                 size_t slot_cap) const {
    attn_->cache_context_kv(main_x, positions, req_offsets, req_slots, slot_cap);
}

std::vector<int64_t> DeepseekV4DecoderLayer::sample_dspark_blocks(infinicore::Tensor residual,
                                                                  const std::vector<int64_t> &anchor_tokens,
                                                                  int block_size,
                                                                  const infinilm::nn::Linear &lm_head) const {
    if (!markov_head_ || !confidence_head_ || !norm_ || block_size <= 0 || anchor_tokens.empty()) {
        throw std::runtime_error("deepseek_v4 mtp: Markov head is only on the last MTP stage");
    }
    const size_t batch = anchor_tokens.size();
    const size_t bs = static_cast<size_t>(block_size);
    auto collapsed = hc_head(residual, hc_head_fn_, hc_head_scale_, hc_head_base_, rms_eps_, hc_eps_);
    auto normed = norm_->forward(collapsed);
    auto logits = lm_head.forward(normed)->contiguous();
    if (logits->size(0) != batch * bs) {
        throw std::runtime_error("deepseek_v4 mtp: draft block length does not match logits");
    }
    const size_t vocab = logits->size(logits->ndim() - 1);
    const auto device = logits->device();
    // Keep all B chains on device as [bs + 1, batch] so step i is a contiguous
    // [batch] slice; drain once at the end and transpose to [batch, bs + 1].
    auto ids = infinicore::Tensor::empty({bs + 1, batch},
                                         infinicore::DataType::I64,
                                         device);
    {
        auto anchors_cpu = infinicore::Tensor::empty({batch}, infinicore::DataType::I64, infinicore::Device::cpu());
        std::memcpy(anchors_cpu->data(), anchor_tokens.data(), batch * sizeof(int64_t));
        ids->narrow({{0, 0, 1}})->view({batch})->copy_from(anchors_cpu->to(device));
    }
    for (size_t i = 0; i < bs; ++i) {
        auto id_t = ids->narrow({{0, i, 1}})->view({batch});
        auto embed = markov_head_->embed_tensor(id_t);
        auto bias = markov_head_->bias(embed)->contiguous();
        auto dst_step = ids->narrow({{0, i + 1, 1}})->view({batch});
        if (!device_markov_add_argmax_bf16(logits, bias, batch, bs, i, dst_step)) {
            infinicore::Tensor step_logits;
            if (batch == 1) {
                step_logits = logits->narrow({{0, i, 1}})->contiguous();
            } else {
                std::vector<infinicore::Tensor> rows;
                rows.reserve(batch);
                for (size_t b = 0; b < batch; ++b) {
                    rows.push_back(logits->narrow({{0, b * bs + i, 1}}));
                }
                step_logits = infinicore::op::cat(rows, 0)->contiguous();
            }
            auto scored = infinicore::op::add(step_logits, bias)->contiguous();
            for (size_t b = 0; b < batch; ++b) {
                auto row = scored->narrow({{0, b, 1}})->view({vocab});
                auto dst = ids->narrow({{0, i + 1, 1}, {1, b, 1}})->view({});
                infinicore::op::random_sample_(dst, row, 0.0f, 1.0f, 1, 1.0f);
            }
        }
    }
    const auto step_major = download_i64(ids);
    std::vector<int64_t> out(batch * (bs + 1));
    for (size_t b = 0; b < batch; ++b) {
        for (size_t i = 0; i <= bs; ++i) {
            out[b * (bs + 1) + i] = step_major[i * batch + b];
        }
    }
    return out;
}

infinicore::Tensor DeepseekV4DecoderLayer::forward(infinicore::Tensor residual,
                                                   const std::vector<int64_t> &positions,
                                                   const std::vector<int64_t> &token_ids,
                                                   const std::vector<size_t> &req_offsets,
                                                   const std::vector<size_t> &req_slots,
                                                   size_t slot_cap) const {
    gpu_timer_set_decode(residual->size(0) == req_slots.size());
    HostScope host_layer(HostBucket::Layer);
    auto section = [](GpuBucket bucket, auto &&fn) {
        GpuScope scope(bucket);
        return fn();
    };
    GpuScope layer_scope(GpuBucket::Layer);
    auto attn_mix = section(GpuBucket::MhcPreAttn, [&] {
        return mhc_pre(residual, hc_attn_fn_, hc_attn_scale_, hc_attn_base_, hc_mult_, rms_eps_, hc_eps_, sinkhorn_iters_);
    });
    auto attn_normed = section(GpuBucket::AttnNorm, [&] {
        return attn_norm_->forward(attn_mix.layer_input);
    });
    auto attn_out = section(GpuBucket::Attn, [&] {
        return attn_->forward(attn_normed, positions, req_offsets, req_slots, slot_cap);
    });
    auto mid = section(GpuBucket::MhcPostAttn, [&] {
        return mhc_post(attn_out, attn_mix.residual, attn_mix.post_mix, attn_mix.comb);
    });

    auto ffn_mix = section(GpuBucket::MhcPreFfn, [&] {
        return mhc_pre(mid, hc_ffn_fn_, hc_ffn_scale_, hc_ffn_base_, hc_mult_, rms_eps_, hc_eps_, sinkhorn_iters_);
    });
    auto ffn_normed = section(GpuBucket::FfnNorm, [&] {
        return ffn_norm_->forward(ffn_mix.layer_input);
    });
    auto ffn_out = section(GpuBucket::Ffn, [&] {
        return ffn_->forward(ffn_normed, token_ids);
    });
    return section(GpuBucket::MhcPostFfn, [&] {
        return mhc_post(ffn_out, ffn_mix.residual, ffn_mix.post_mix, ffn_mix.comb);
    });
}

} // namespace infinilm::models::deepseek_v4
