#include "weights.hpp"
#include "engine/distributed/communication_group.hpp"

#include <stdexcept>
#include <string>

namespace infinilm::models::deepseek_v4 {
namespace {
using Json = nlohmann::json;

void validate_precision(const Json &quant) {
    const auto &groups = quant.at("config_groups");
    if (quant.at("quant_method") != "compressed-tensors" || quant.at("format") != "iluvatar-mixed"
        || !groups.is_object() || groups.size() != 4) {
        throw std::invalid_argument("DeepSeek V4 requires the Iluvatar mixed checkpoint format");
    }
    const auto check = [](const Json &q, int bits, const char *strategy, bool dynamic) {
        return q.at("type") == "int" && q.at("num_bits") == bits && q.at("strategy") == strategy
            && q.at("symmetric") == true && q.at("dynamic") == dynamic
            && (!q.contains("group_size") || q.at("group_size").is_null());
    };
    for (const std::string name : {"routed_experts", "shared_experts", "dense_linears", "wo_a_w8a16"}) {
        const auto &group = groups.at(name);
        const auto &layout = group.at("iluvatar");
        const auto &act = group.at("input_activations");
        const bool routed = name == "routed_experts";
        const bool wo_a = name == "wo_a_w8a16";
        if (!check(group.at("weights"), routed ? 4 : 8, "channel", false)
            || (wo_a ? !act.is_null() : !check(act, 8, "token", true))
            || (group.contains("output_activations") && !group.at("output_activations").is_null())
            || (wo_a ? layout.at("bmm_w8a16_gemm_format") != "k16n16" : layout.at("gemm_format") != "TN")
            || (routed && layout.at("pack_version") != 2)) {
            throw std::invalid_argument("Unsupported DeepSeek V4 quantization group: " + name);
        }
    }
}
} // namespace

void validate_layout(const Json &c) {
    if (c.at("model_type") != "deepseek_v4" || c.at("torch_dtype") != "bfloat16"
        || c.at("expert_dtype") != "w4a8" || c.at("scoring_func") != "sqrtsoftplus"
        || c.at("norm_topk_prob") != true || c.at("n_shared_experts") != 1) {
        throw std::invalid_argument("Unsupported DeepSeek V4 precision or routing");
    }
    validate_precision(c.at("quantization_config"));
    for (const auto *key : {"hidden_size", "vocab_size", "hc_mult", "head_dim", "q_lora_rank", "o_lora_rank",
                            "num_attention_heads", "o_groups", "n_routed_experts", "num_experts_per_tok",
                            "moe_intermediate_size", "num_hidden_layers", "index_n_heads", "index_head_dim",
                            "qk_rope_head_dim", "dspark_markov_rank"}) {
        if (!c.at(key).is_number_integer() || c.at(key) <= 0) {
            throw std::invalid_argument(std::string("Invalid DeepSeek V4 dimension: ") + key);
        }
    }
    const auto &ratios = c.at("compress_ratios");
    if (c.at("num_attention_heads").get<size_t>() % c.at("o_groups").get<size_t>()
        || c.at("hidden_size").get<size_t>() % 32 || c.at("moe_intermediate_size").get<size_t>() % 32
        || c.at("qk_rope_head_dim").get<size_t>() % 2 || c.at("qk_rope_head_dim") > c.at("head_dim")
        || c.at("num_experts_per_tok") > c.at("n_routed_experts")
        || !c.at("num_hash_layers").is_number_integer() || c.at("num_hash_layers") < 0
        || c.at("num_hash_layers") > c.at("num_hidden_layers")
        || !ratios.is_array() || ratios.size() != c.at("num_hidden_layers").get<size_t>() + 3) {
        throw std::invalid_argument("Invalid DeepSeek V4 attention, expert or draft layout");
    }
    for (const auto &ratio : ratios) {
        if (ratio != 0 && ratio != 4 && ratio != 128) {
            throw std::invalid_argument("Unsupported DeepSeek V4 compression ratio");
        }
    }
}

Weights::Weights(runtime::Runtime &runtime, const Json &c, const engine::distributed::RankInfo &rank) {
    validate_layout(c);
    using D = runtime::DataType;
    const size_t h = c.at("hidden_size"), v = c.at("vocab_size"), m = c.at("hc_mult");
    const size_t d = c.at("head_dim"), q = c.at("q_lora_rank"), o = c.at("o_lora_rank");
    const size_t heads = c.at("num_attention_heads"), groups = c.at("o_groups");
    const size_t experts = c.at("n_routed_experts"), width = c.at("moe_intermediate_size");
    const size_t layers = c.at("num_hidden_layers"), hashes = c.at("num_hash_layers");
    const size_t idx_heads = c.at("index_n_heads"), idx_dim = c.at("index_head_dim");
    const size_t markov = c.at("dspark_markov_rank"), topk = c.at("num_experts_per_tok");
    if (rank.tp_size <= 0 || rank.tp_rank < 0 || rank.tp_rank >= rank.tp_size || experts % rank.tp_size
        || rank.pp_size != 1) {
        throw std::invalid_argument("DeepSeek V4 requires equally partitioned routed experts and no PP");
    }
    const auto add = [&](const std::string &key, D dtype, const runtime::Shape &shape) {
        bind_weight(key, weights::Weight(runtime, shape, dtype));
    };
    const auto linear = [&](const std::string &name, size_t n, size_t k, bool packed = false) {
        add(name + ".weight", D::kInt8, {n, packed ? k / 2 : k});
        add(name + ".weight_scale", D::kFloat32, {packed ? 1 : n, packed ? n : 1});
    };
    const auto head = [&](const std::string &p) {
        add(p + "hc_head_fn", D::kFloat32, {m, m * h});
        add(p + "hc_head_scale", D::kFloat32, {1});
        add(p + "hc_head_base", D::kFloat32, {m});
        add(p + "norm.weight", D::kBFloat16, {h});
    };
    add("embed.weight", D::kBFloat16, {v, h});
    add("head.weight", D::kBFloat16, {v, h});
    head("");

    // The checkpoint contains three draft blocks in addition to the decoder.
    for (size_t i = 0; i < layers + 3; ++i) {
        const size_t ratio = c.at("compress_ratios").at(i);
        const auto p = (i < layers ? "layers." + std::to_string(i) : "mtp." + std::to_string(i - layers)) + ".";
        if (i == layers) {
            add(p + "main_norm.weight", D::kBFloat16, {h});
            linear(p + "main_proj", h, 3 * h);
        }
        if (i == layers + 2) {
            head(p);
            add(p + "confidence_head.proj.weight", D::kBFloat16, {1, h + markov});
            add(p + "markov_head.markov_w1.weight", D::kBFloat16, {v, markov});
            add(p + "markov_head.markov_w2.weight", D::kBFloat16, {v, markov});
        }
        for (const auto *block : {"attn", "ffn"}) {
            add(p + block + "_norm.weight", D::kBFloat16, {h});
            const auto name = p + "hc_" + block;
            add(name + "_fn", D::kFloat32, {m * (m + 2), m * h});
            add(name + "_scale", D::kFloat32, {3});
            add(name + "_base", D::kFloat32, {m * (m + 2)});
        }
        const auto a = p + "attn.";
        add(a + "attn_sink", D::kFloat32, {heads});
        add(a + "q_norm.weight", D::kBFloat16, {q});
        add(a + "kv_norm.weight", D::kBFloat16, {d});
        linear(a + "wq_a", q, h);
        linear(a + "wq_b", heads * d, q);
        linear(a + "wkv", d, h);
        linear(a + "wo_a", groups * o, heads * d / groups);
        linear(a + "wo_b", h, groups * o);
        const auto compressor = [&](const std::string &name, size_t dim) {
            const size_t size = ratio == 4 ? 2 * dim : dim;
            add(name + "ape", D::kFloat32, {ratio, size});
            add(name + "norm.weight", D::kBFloat16, {dim});
            add(name + "wkv.weight", D::kBFloat16, {size, h});
            add(name + "wgate.weight", D::kBFloat16, {size, h});
        };
        if (ratio) {
            compressor(a + "compressor.", d);
        }
        if (ratio == 4) {
            add(a + "indexer.weights_proj.weight", D::kBFloat16, {idx_heads, h});
            linear(a + "indexer.wq_b", idx_heads * idx_dim, q);
            compressor(a + "indexer.compressor.", idx_dim);
        }
        const auto f = p + "ffn.";
        add(f + "gate.weight", D::kBFloat16, {experts, h});
        if (i < hashes) {
            add(f + "gate.tid2eid", D::kInt64, {v, topk});
        } else {
            add(f + "gate.bias", D::kFloat32, {experts});
        }
        const auto expert = [&](const std::string &name, bool packed) {
            linear(name + "w1", width, h, packed);
            linear(name + "w2", h, width, packed);
            linear(name + "w3", width, h, packed);
        };
        expert(f + "shared_experts.", false);
        // Only routed experts are sharded. Keep each TN-v2 expert intact.
        for (size_t e = rank.tp_rank; e < experts; e += rank.tp_size) {
            expert(f + "experts." + std::to_string(e) + ".", true);
        }
    }
}

} // namespace infinilm::models::deepseek_v4
