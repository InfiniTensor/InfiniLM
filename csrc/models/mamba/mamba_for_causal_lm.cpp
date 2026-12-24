#include "mamba_for_causal_lm.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "infinicore/context/context.hpp"
#include "infinicore/ops/gemm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <infinirt.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::mamba {
namespace {

struct MambaGenTimer {
    bool enabled = std::getenv("INFINI_MODEL_TIMER") != nullptr;
    std::string out_json_path = []() -> std::string {
        const char *p = std::getenv("INFINI_MODEL_TIMER_JSON");
        return p ? std::string(p) : std::string();
    }();
    bool dev_ok = false;
    infiniDevice_t dev_kind{};
    int dev_id = 0;
    std::mutex mu;
    void capture_device() {
        if (!dev_ok) {
            dev_ok = infinirtGetDevice(&dev_kind, &dev_id) == INFINI_STATUS_SUCCESS;
        }
    }
    struct Entry {
        int kind = 0;   // 0: conv1d+silu, 1: selective_scan
        int bucket = 0; // 0: prefill, 1: decode
        size_t seq = 0;
        infinirtEvent_t a = nullptr, b = nullptr;
    };
    std::vector<Entry> pending;
    double ms[2][2] = {{0, 0}, {0, 0}};
    size_t calls[2][2] = {{0, 0}, {0, 0}};
    size_t last_seq[2][2] = {{0, 0}, {0, 0}};

    void push(const Entry &e) {
        std::lock_guard<std::mutex> g(mu);
        pending.push_back(e);
    }

    // Drain completed GPU events at step boundary (only active when INFINI_MODEL_TIMER=1)
    // and atomically persist cumulative totals to INFINI_MODEL_TIMER_JSON.
    void drain_and_flush_step() {
        if (!enabled) {
            return;
        }
        std::vector<Entry> batch;
        {
            std::lock_guard<std::mutex> g(mu);
            if (pending.empty()) {
                return;
            }
            batch.swap(pending);
        }
        if (dev_ok) {
            infinirtSetDevice(dev_kind, dev_id);
        }
        for (const auto &e : batch) {
            float m = 0.0f;
            infinirtEventSynchronize(e.b);
            infinirtEventElapsedTime(&m, e.a, e.b);
            infinirtEventDestroy(e.a);
            infinirtEventDestroy(e.b);
            ms[e.kind][e.bucket] += m;
            calls[e.kind][e.bucket] += 1;
            last_seq[e.kind][e.bucket] = e.seq;
        }
        if (!out_json_path.empty()) {
            const std::string tmp = out_json_path + ".tmp";
            if (FILE *fp = std::fopen(tmp.c_str(), "w")) {
                std::fprintf(
                    fp,
                    "{\n"
                    "  \"conv_prefill\": {\"calls\": %zu, \"total_ms\": %.6f, \"avg_ms\": %.6f},\n"
                    "  \"conv_decode\":  {\"calls\": %zu, \"total_ms\": %.6f, \"avg_ms\": %.6f},\n"
                    "  \"scan_prefill\": {\"calls\": %zu, \"total_ms\": %.6f, \"avg_ms\": %.6f},\n"
                    "  \"scan_decode\":  {\"calls\": %zu, \"total_ms\": %.6f, \"avg_ms\": %.6f}\n"
                    "}\n",
                    calls[0][0], ms[0][0], calls[0][0] ? ms[0][0] / calls[0][0] : 0.0,
                    calls[0][1], ms[0][1], calls[0][1] ? ms[0][1] / calls[0][1] : 0.0,
                    calls[1][0], ms[1][0], calls[1][0] ? ms[1][0] / calls[1][0] : 0.0,
                    calls[1][1], ms[1][1], calls[1][1] ? ms[1][1] / calls[1][1] : 0.0);
                std::fclose(fp);
                std::rename(tmp.c_str(), out_json_path.c_str());
            }
        }
    }

    ~MambaGenTimer() {
        if (!enabled) {
            return;
        }
        drain_and_flush_step();
        const char *phase_names[2] = {"prefill", "decode"};
        const char *kind_names[2] = {"METRIC_MAMBA_CONV", "METRIC_MAMBA_SCAN"};
        for (int k = 0; k < 2; ++k) {
            for (int b = 0; b < 2; ++b) {
                if (calls[k][b] == 0) {
                    continue;
                }
                std::fprintf(stderr,
                             "%s %s seq %zu calls %zu total_ms %.3f avg_ms %.4f\n",
                             kind_names[k],
                             phase_names[b],
                             last_seq[k][b],
                             calls[k][b],
                             ms[k][b],
                             ms[k][b] / static_cast<double>(calls[k][b]));
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (calls[1][b] == 0) {
                continue;
            }
            std::fprintf(stderr,
                         "METRIC_MAMBA_GEN %s seq %zu calls %zu total_ms %.3f avg_ms %.4f\n",
                         phase_names[b],
                         last_seq[1][b],
                         calls[1][b],
                         ms[1][b],
                         ms[1][b] / static_cast<double>(calls[1][b]));
        }
        std::fflush(stderr);
    }
};

MambaGenTimer &mamba_gen_timer() {
    static MambaGenTimer timer;
    return timer;
}

} // namespace

std::shared_ptr<infinilm::config::ModelConfig>
create_mamba_model_config(std::shared_ptr<infinilm::config::ModelConfig> config) {
    const std::string model_type = config->get<std::string>("model_type");
    if (model_type != "mamba") {
        throw std::runtime_error("mamba config creator called for non-mamba model");
    }
    auto &j = config->get_config_json();
    j["hidden_size"] = j.value("hidden_size", j.value("d_model", 2048));
    j["num_hidden_layers"] = j.value("num_hidden_layers", j.value("n_layer", 48));
    j["intermediate_size"] = j.value("intermediate_size", j["hidden_size"].get<size_t>() * j.value("expand", 2));
    j["layer_norm_epsilon"] = j.value("layer_norm_epsilon", 1e-5);
    j["rms_norm_eps"] = j.value("rms_norm_eps", j["layer_norm_epsilon"]);
    j["state_size"] = j.value("state_size", 16);
    j["conv_kernel"] = j.value("conv_kernel", 4);
    j["time_step_rank"] = j.value("time_step_rank", (j["hidden_size"].get<size_t>() + 15) / 16);
    j["use_bias"] = j.value("use_bias", false);
    j["use_conv_bias"] = j.value("use_conv_bias", true);
    j["max_position_embeddings"] = j.value("max_position_embeddings", 8192);
    return config;
}

MambaMixer::MambaMixer(std::shared_ptr<infinilm::config::ModelConfig> config,
                       size_t layer_idx,
                       const infinicore::Device &device)
    : layer_idx_(layer_idx) {
    const auto &dtype = config->get_dtype();
    const size_t hidden_size = config->get<size_t>("hidden_size");
    intermediate_size_ = config->get<size_t>("intermediate_size");
    state_size_ = config->get<size_t>("state_size");
    time_step_rank_ = config->get<size_t>("time_step_rank");
    conv_kernel_ = config->get<size_t>("conv_kernel");
    const bool use_bias = config->get_or<bool>("use_bias", false);
    const bool use_conv_bias = config->get_or<bool>("use_conv_bias", true);

    INFINICORE_NN_MODULE_INIT(in_proj, hidden_size, intermediate_size_ * 2, use_bias, dtype, device);
    INFINICORE_NN_MODULE_INIT(x_proj, intermediate_size_, time_step_rank_ + state_size_ * 2, false, dtype, device);
    INFINICORE_NN_MODULE_INIT(dt_proj, time_step_rank_, intermediate_size_, true, dtype, device);
    INFINICORE_NN_MODULE_INIT(out_proj, intermediate_size_, hidden_size, use_bias, dtype, device);
    INFINICORE_NN_PARAMETER_INIT(conv1d_weight, ({intermediate_size_, 1, conv_kernel_}, dtype, device));
    if (use_conv_bias) {
        INFINICORE_NN_PARAMETER_INIT(conv1d_bias, ({intermediate_size_}, dtype, device));
    }
    INFINICORE_NN_PARAMETER_INIT(A_log, ({intermediate_size_, state_size_}, dtype, device));
    INFINICORE_NN_PARAMETER_INIT(D, ({intermediate_size_}, dtype, device));
    dt_bias_zero_ = infinicore::Tensor::zeros({intermediate_size_}, dtype, device);
}

infinicore::Tensor MambaMixer::forward(const infinicore::Tensor &hidden_states,
                                       const MambaStepMeta &meta) const {
    auto x_mut = const_cast<infinicore::Tensor &>(hidden_states);
    auto projected = in_proj_->forward(x_mut);
    const size_t batch = projected->size(0);
    const size_t seq_len = projected->size(1);

    // Zero-copy strided views: both causal_conv1d and mamba_selective_scan natively support strided s1.
    auto x = projected->narrow({{2, 0, intermediate_size_}});
    auto gate = projected->narrow({{2, intermediate_size_, intermediate_size_}});

    auto &cache_vec = infinilm::global_state::get_forward_context().kv_cache_vec;
    const size_t conv_idx = layer_idx_ * 2;
    const size_t ssm_idx = conv_idx + 1;
    if (cache_vec.size() <= ssm_idx) {
        throw std::runtime_error("MambaMixer: Mamba state cache is not allocated");
    }
    auto conv_state = cache_vec[conv_idx];
    auto ssm_state = cache_vec[ssm_idx];

    auto &mt = mamba_gen_timer();
    const int phase_bucket = meta.is_decode ? 1 : 0;
    infinirtStream_t mstream = mt.enabled ? infinicore::context::getStream() : nullptr;

    MambaGenTimer::Entry conv_entry{};
    if (mt.enabled) {
        mt.capture_device();
        conv_entry.kind = 0;
        conv_entry.bucket = phase_bucket;
        conv_entry.seq = seq_len;
        infinirtEventCreate(&conv_entry.a);
        infinirtEventCreate(&conv_entry.b);
        infinirtEventRecord(conv_entry.a, mstream);
    }

    auto conv_out = infinicore::Tensor::empty({batch, seq_len, intermediate_size_}, x->dtype(), x->device());
    {
        infinirt_prof::ScopedEvent _prof_conv(
            INFINI_PROF_MAMBA_STATE, INFINI_PROF_LAYER_OP_DISPATCH,
            INFINI_PROF_TS_STEADY_CLOCK, -1,
            static_cast<int32_t>(seq_len), static_cast<int32_t>(meta.num_requests),
            static_cast<int32_t>(state_size_), static_cast<uint32_t>(phase_bucket),
            "mamba_conv1d");
        infinirtStream_t pstream = infinirt_prof::is_active() ? infinicore::context::getStream() : nullptr;
        const int gslot = infinirt_prof::is_active()
            ? infinirtSpecProfAsyncBegin(0, pstream, INFINI_PROF_MAMBA_STATE, INFINI_PROF_LAYER_DEVICE_TRACE,
                                         static_cast<int32_t>(seq_len), static_cast<int32_t>(meta.num_requests),
                                         static_cast<int32_t>(state_size_), "mamba_conv1d")
            : -1;
        if (meta.indexed_pool) {
            infinicore::op::causal_conv1d_(
                conv_out,
                conv_state,
                std::nullopt,
                x,
                conv1d_weight_,
                conv1d_bias_ ? std::optional<infinicore::Tensor>(conv1d_bias_) : std::nullopt,
                meta.cu_seqlens,
                meta.init_state_indices,
                meta.final_state_indices);
        } else {
            infinicore::op::causal_conv1d_(
                conv_out,
                conv_state,
                conv_state,
                x,
                conv1d_weight_,
                conv1d_bias_ ? std::optional<infinicore::Tensor>(conv1d_bias_) : std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt);
        }
        infinicore::op::silu_(conv_out, conv_out);
        if (gslot >= 0) {
            infinirtSpecProfAsyncEnd(gslot, pstream);
        }
    }
    if (infinirt_prof::is_active()) {
        infinirtSpecProfRecord(INFINI_PROF_STATE_CACHE, INFINI_PROF_LAYER_RUNTIME,
                               INFINI_PROF_TS_STEADY_CLOCK, -1, infinirtSpecProfNowNs(), 0u,
                               static_cast<int32_t>(seq_len), static_cast<int32_t>(batch),
                               static_cast<int32_t>(state_size_), 0u, "mamba_conv_state_cache_update");
    }

    if (mt.enabled) {
        infinirtEventRecord(conv_entry.b, mstream);
        mt.push(conv_entry);
    }

    auto ssm_params_in = conv_out;
    auto ssm_params = x_proj_->forward(ssm_params_in);

    // Zero-copy strided GEMM for dt_proj (eliminates both time_step->contiguous() rearrange
    // AND dt_proj.bias broadcast rearrange by fusing dt_proj.bias into mamba_selective_scan!).
    auto time_step = ssm_params->narrow({{2, 0, time_step_rank_}});
    auto b = ssm_params->narrow({{2, time_step_rank_, state_size_}});
    auto c = ssm_params->narrow({{2, time_step_rank_ + state_size_, state_size_}});

    auto dt = infinicore::Tensor::empty({batch, seq_len, intermediate_size_}, ssm_params->dtype(), ssm_params->device());
    auto dt_weight_t = dt_proj_->weight()->permute({1, 0});
    infinicore::op::gemm_(dt, time_step, dt_weight_t, 1.0f, 0.0f);
    auto dt_bias_arg = dt_proj_->has_bias() ? dt_proj_->bias() : dt_bias_zero_;

    MambaGenTimer::Entry scan_entry{};
    if (mt.enabled) {
        mt.capture_device();
        scan_entry.kind = 1;
        scan_entry.bucket = phase_bucket;
        scan_entry.seq = seq_len;
        infinirtEventCreate(&scan_entry.a);
        infinirtEventCreate(&scan_entry.b);
        infinirtEventRecord(scan_entry.a, mstream);
    }

    infinicore::Tensor scan;
    {
        infinirt_prof::ScopedEvent _prof_scan(
            INFINI_PROF_MAMBA_STATE, INFINI_PROF_LAYER_OP_DISPATCH,
            INFINI_PROF_TS_STEADY_CLOCK, -1,
            static_cast<int32_t>(seq_len), static_cast<int32_t>(meta.num_requests),
            static_cast<int32_t>(state_size_), static_cast<uint32_t>(phase_bucket),
            "mamba_selective_scan");
        infinirtStream_t pstream = infinirt_prof::is_active() ? infinicore::context::getStream() : nullptr;
        const int gslot = infinirt_prof::is_active()
            ? infinirtSpecProfAsyncBegin(0, pstream, INFINI_PROF_MAMBA_STATE, INFINI_PROF_LAYER_DEVICE_TRACE,
                                         static_cast<int32_t>(seq_len), static_cast<int32_t>(meta.num_requests),
                                         static_cast<int32_t>(state_size_), "mamba_selective_scan")
            : -1;
        scan = infinicore::op::mamba_selective_scan(
            conv_out,
            dt,
            b,
            c,
            A_log_,
            D_,
            gate,
            dt_bias_arg,
            ssm_state,
            meta.indexed_pool ? meta.cu_seqlens : std::nullopt,
            meta.indexed_pool ? meta.init_state_indices : std::nullopt,
            meta.indexed_pool ? meta.final_state_indices : std::nullopt);
        if (gslot >= 0) {
            infinirtSpecProfAsyncEnd(gslot, pstream);
        }
    }
    if (infinirt_prof::is_active()) {
        infinirtSpecProfRecord(INFINI_PROF_STATE_CACHE, INFINI_PROF_LAYER_RUNTIME,
                               INFINI_PROF_TS_STEADY_CLOCK, -1, infinirtSpecProfNowNs(), 0u,
                               static_cast<int32_t>(seq_len), static_cast<int32_t>(batch),
                               static_cast<int32_t>(state_size_), 1u, "mamba_ssm_state_cache_update");
    }

    if (mt.enabled) {
        infinirtEventRecord(scan_entry.b, mstream);
        mt.push(scan_entry);
    }

    auto scan_mut = scan;
    return out_proj_->forward(scan_mut);
}

MambaBlock::MambaBlock(std::shared_ptr<infinilm::config::ModelConfig> config,
                       size_t layer_idx,
                       const infinicore::Device &device) {
    const auto &dtype = config->get_dtype();
    const size_t hidden_size = config->get<size_t>("hidden_size");
    const double eps = config->get<double>("layer_norm_epsilon");
    INFINICORE_NN_MODULE_INIT(norm, hidden_size, eps, dtype, device);
    INFINICORE_NN_MODULE_INIT(mixer, config, layer_idx, device);
}

infinicore::Tensor MambaBlock::forward(const infinicore::Tensor &hidden_states,
                                       const MambaStepMeta &meta) const {
    auto residual = hidden_states;
    auto x = norm_->forward(hidden_states);
    x = mixer_->forward(x, meta);
    infinicore::op::add_(x, x, residual);
    return x;
}

MambaModel::MambaModel(std::shared_ptr<infinilm::config::ModelConfig> config,
                       const infinicore::Device &device) {
    const auto &dtype = config->get_dtype();
    const size_t vocab_size = config->get<size_t>("vocab_size");
    const size_t hidden_size = config->get<size_t>("hidden_size");
    const size_t num_hidden_layers = config->get<size_t>("num_hidden_layers");
    const double eps = config->get<double>("layer_norm_epsilon");
    INFINICORE_NN_MODULE_INIT(embeddings, vocab_size, hidden_size, std::nullopt, dtype, device);
    layers_.reserve(num_hidden_layers);
    for (size_t i = 0; i < num_hidden_layers; ++i) {
        layers_.push_back(this->register_module<MambaBlock>("layers." + std::to_string(i), config, i, device));
    }
    INFINICORE_NN_MODULE_INIT(norm_f, hidden_size, eps, dtype, device);
}

infinicore::Tensor MambaModel::forward(const infinilm::InfinilmModel::Input &input) const {
    auto input_ids = input.input_ids.value();
    if (input_ids->shape().size() == 1) {
        input_ids = input_ids->view({1, input_ids->shape()[0]});
    }
    const size_t total_tokens = input_ids->size(0) * input_ids->size(1);

    MambaStepMeta meta{};
    meta.indexed_pool = input.mamba_init_state_indices.has_value() && input.mamba_final_state_indices.has_value();
    if (meta.indexed_pool) {
        meta.cu_seqlens = input.input_offsets;
        meta.init_state_indices = input.mamba_init_state_indices;
        meta.final_state_indices = input.mamba_final_state_indices;
        meta.num_requests = input.mamba_init_state_indices.value()->size(0);
        meta.is_decode = (meta.num_requests > 0 && total_tokens == meta.num_requests);
    } else {
        meta.num_requests = input_ids->size(0);
        meta.is_decode = (input_ids->size(1) == 1);
        if (input.past_sequence_lengths.has_value()) {
            auto past_cpu = input.past_sequence_lengths.value()->to(infinicore::Device::cpu());
            if (past_cpu->numel() > 0 && reinterpret_cast<const int32_t *>(past_cpu->data())[0] == 0) {
                auto &cache_vec = infinilm::global_state::get_forward_context().kv_cache_vec;
                for (auto &state : cache_vec) {
                    if (state && state->numel() > 0) {
                        ::set_zeros_device_async(state);
                    }
                }
            }
        }
    }

    auto hidden_states = embeddings_->forward(input_ids);
    for (const auto &layer : layers_) {
        hidden_states = layer->forward(hidden_states, meta);
    }
    auto out = norm_f_->forward(hidden_states);
    if (mamba_gen_timer().enabled) {
        mamba_gen_timer().drain_and_flush_step();
    }
    return out;
}

MambaForCausalLM::MambaForCausalLM(std::shared_ptr<infinilm::config::ModelConfig> config,
                                   const infinicore::Device &device) {
    model_config_ = config;
    const auto &dtype = config->get_dtype();
    const size_t hidden_size = config->get<size_t>("hidden_size");
    const size_t vocab_size = config->get<size_t>("vocab_size");
    INFINICORE_NN_MODULE_INIT(backbone, config, device);
    INFINICORE_NN_MODULE_INIT(lm_head, hidden_size, vocab_size, false, dtype, device);
}

InfinilmModel::Output MambaForCausalLM::forward(const InfinilmModel::Input &input) const {
    auto hidden_states = backbone_->forward(input);
    // On Prefill, only project the last token of each request through lm_head to avoid
    // allocating [1, total_tokens, vocab_size] and running a huge redundant GEMM.
    if (!input.sample_all_positions && input.input_offsets.has_value()
        && hidden_states->ndim() == 3 && hidden_states->size(0) == 1) {
        const size_t n_req = input.input_offsets.value()->size(0) - 1;
        const size_t total_tokens = hidden_states->size(1);
        if (n_req > 0 && total_tokens > n_req) {
            auto offs_cpu = input.input_offsets.value()->to(infinicore::Device::cpu());
            const auto *offs = reinterpret_cast<const int32_t *>(offs_cpu->data());
            const size_t hidden_size = hidden_states->size(2);
            auto last_hidden = infinicore::Tensor::empty({1, n_req, hidden_size}, hidden_states->dtype(), hidden_states->device());
            for (size_t i = 0; i < n_req; ++i) {
                const size_t last_idx = static_cast<size_t>(offs[i + 1] - 1);
                last_hidden->narrow({{1, i, 1}})->copy_from(hidden_states->narrow({{1, last_idx, 1}}));
            }
            auto logits = lm_head_->forward(last_hidden);
            return {logits};
        }
    }
    auto logits = lm_head_->forward(hidden_states);
    return {logits};
}

void MambaForCausalLM::reset_cache(const cache::CacheConfig *cache_config) {
    if (nullptr == cache_config) {
        InfinilmModel::reset_cache(nullptr);
        return;
    }
    cache_config_ = cache_config->unique_copy();
    auto &cache_vec = infinilm::global_state::get_forward_context().kv_cache_vec;
    cache_vec.clear();
    const size_t num_layers = model_config_->get<size_t>("num_hidden_layers");
    const size_t intermediate = model_config_->get<size_t>("intermediate_size");
    const size_t state_size = model_config_->get<size_t>("state_size");
    const size_t conv_kernel = model_config_->get<size_t>("conv_kernel");
    size_t max_batch_size = 1;
    if (auto static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config)) {
        max_batch_size = static_config->max_batch_size();
    } else if (auto paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config)) {
        max_batch_size = std::max<size_t>(2, paged_config->num_blocks() / 4);
    }
    const auto &dtype = model_config_->get_dtype();
    const auto device = infinicore::context::getDevice();
    cache_vec.reserve(num_layers * 2);
    for (size_t i = 0; i < num_layers; ++i) {
        cache_vec.push_back(infinicore::Tensor::zeros({max_batch_size, intermediate, conv_kernel - 1}, dtype, device));
        cache_vec.push_back(infinicore::Tensor::zeros({max_batch_size, intermediate, state_size}, infinicore::DataType::F32, device));
    }
}

} // namespace infinilm::models::mamba

namespace {
INFINILM_REGISTER_CAUSAL_LM_MODEL(
    mamba,
    infinilm::models::mamba::MambaForCausalLM,
    infinilm::models::mamba::create_mamba_model_config);
} // namespace
