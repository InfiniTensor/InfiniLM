#include "mamba_for_causal_lm.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "infinicore/context/context.hpp"
#include <cstdio>
#include <cstdlib>
#include <infinirt.h>
#include <stdexcept>
#include <vector>

namespace infinilm::models::mamba {
namespace {

struct MambaGenTimer {
    bool enabled = std::getenv("INFINI_MODEL_TIMER") != nullptr;
    bool dev_ok = false;
    infiniDevice_t dev_kind{};
    int dev_id = 0;
    void capture_device() {
        if (!dev_ok) {
            dev_ok = infinirtGetDevice(&dev_kind, &dev_id) == INFINI_STATUS_SUCCESS;
        }
    }
    struct Entry {
        int bucket = 0; // 0: prefill, 1: decode
        size_t seq = 0;
        infinirtEvent_t a = nullptr, b = nullptr;
    };
    std::vector<Entry> entries;
    ~MambaGenTimer() {
        if (!enabled || entries.empty()) {
            return;
        }
        if (dev_ok) {
            infinirtSetDevice(dev_kind, dev_id);
        }
        const char *names[2] = {"prefill", "decode"};
        double ms[2] = {0, 0};
        size_t calls[2] = {0, 0};
        size_t last_seq[2] = {0, 0};
        for (const auto &e : entries) {
            float m = 0.0f;
            infinirtEventSynchronize(e.b);
            infinirtEventElapsedTime(&m, e.a, e.b);
            infinirtEventDestroy(e.a);
            infinirtEventDestroy(e.b);
            ms[e.bucket] += m;
            calls[e.bucket] += 1;
            last_seq[e.bucket] = e.seq;
        }
        for (int b = 0; b < 2; ++b) {
            if (calls[b] == 0) {
                continue;
            }
            std::fprintf(stderr,
                         "METRIC_MAMBA_GEN %s seq %zu calls %zu total_ms %.3f avg_ms %.4f\n",
                         names[b],
                         last_seq[b],
                         calls[b],
                         ms[b],
                         ms[b] / static_cast<double>(calls[b]));
        }
    }
};

MambaGenTimer &mamba_gen_timer() {
    thread_local MambaGenTimer timer;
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

infinicore::Tensor MambaMixer::forward(const infinicore::Tensor &hidden_states) const {
    auto x_mut = const_cast<infinicore::Tensor &>(hidden_states);
    auto projected = in_proj_->forward(x_mut);
    const size_t batch = projected->size(0);
    const size_t seq_len = projected->size(1);
    const bool single_token = (batch == 1 && seq_len == 1);
    infinicore::Tensor x;
    infinicore::Tensor gate;
    if (single_token) {
        auto proj_1d = projected->view({intermediate_size_ * 2});
        x = proj_1d->narrow({{0, 0, intermediate_size_}})->view({1, 1, intermediate_size_});
        gate = proj_1d->narrow({{0, intermediate_size_, intermediate_size_}})->view({1, 1, intermediate_size_});
    } else {
        x = projected->narrow({{2, 0, intermediate_size_}})->contiguous();
        gate = projected->narrow({{2, intermediate_size_, intermediate_size_}})->contiguous();
    }

    auto &cache_vec = infinilm::global_state::get_forward_context().kv_cache_vec;
    const size_t conv_idx = layer_idx_ * 2;
    const size_t ssm_idx = conv_idx + 1;
    if (cache_vec.size() <= ssm_idx) {
        throw std::runtime_error("MambaMixer: Mamba state cache is not allocated");
    }
    auto conv_state = cache_vec[conv_idx];
    auto ssm_state = cache_vec[ssm_idx];

    auto conv_out = infinicore::Tensor::empty(x->shape(), x->dtype(), x->device());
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
    infinicore::op::silu_(conv_out, conv_out);

    auto ssm_params_in = conv_out;
    auto ssm_params = x_proj_->forward(ssm_params_in);
    infinicore::Tensor time_step;
    infinicore::Tensor b;
    infinicore::Tensor c;
    if (single_token) {
        auto p1d = ssm_params->view({time_step_rank_ + state_size_ * 2});
        time_step = p1d->narrow({{0, 0, time_step_rank_}})->view({1, 1, time_step_rank_});
        b = p1d->narrow({{0, time_step_rank_, state_size_}})->view({1, 1, state_size_});
        c = p1d->narrow({{0, time_step_rank_ + state_size_, state_size_}})->view({1, 1, state_size_});
    } else {
        time_step = ssm_params->narrow({{2, 0, time_step_rank_}})->contiguous();
        b = ssm_params->narrow({{2, time_step_rank_, state_size_}})->contiguous();
        c = ssm_params->narrow({{2, time_step_rank_ + state_size_, state_size_}})->contiguous();
    }
    auto dt_in = time_step;
    auto dt = dt_proj_->forward(dt_in);
    auto &mt = mamba_gen_timer();
    MambaGenTimer::Entry mentry{};
    infinirtStream_t mstream = mt.enabled ? infinicore::context::getStream() : nullptr;
    if (mt.enabled) {
        mt.capture_device();
        const size_t seq = conv_out->size(1);
        mentry.bucket = seq > 1 ? 0 : 1;
        mentry.seq = seq;
        infinirtEventCreate(&mentry.a);
        infinirtEventCreate(&mentry.b);
        infinirtEventRecord(mentry.a, mstream);
    }
    auto scan = infinicore::op::mamba_selective_scan(conv_out, dt, b, c, A_log_, D_, gate, dt_bias_zero_, ssm_state);
    if (mt.enabled) {
        infinirtEventRecord(mentry.b, mstream);
        mt.entries.push_back(mentry);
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

infinicore::Tensor MambaBlock::forward(const infinicore::Tensor &hidden_states) const {
    auto residual = hidden_states;
    auto x = norm_->forward(hidden_states);
    x = mixer_->forward(x);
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
    auto input_ids = input.input_ids.value();
    if (input_ids->shape().size() == 1) {
        input_ids = input_ids->view({1, input_ids->shape()[0]});
    }
    auto hidden_states = embeddings_->forward(input_ids);
    for (const auto &layer : layers_) {
        hidden_states = layer->forward(hidden_states);
    }
    return norm_f_->forward(hidden_states);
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
        max_batch_size = paged_config->num_blocks();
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
