// CPU regression for the optional C++ ATen backend. From the repository root
// set TORCH_ROOT and INFINILM_DSV4_ROOT, then use the backend's libstdc++ ABI:
// c++ -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -I"$TORCH_ROOT/include"
//   -Icsrc/models/deepseek_v4/aten -Ithird_party/json/single_include
//   test/native/deepseek_v4_attention_test.cpp -L"$INFINILM_DSV4_ROOT"
//   -L"$TORCH_ROOT/lib" -linfinilm_dsv4 -ltorch_cpu -lc10 -o attention_test
// Run with the same library path as the backend and OMP_NUM_THREADS=1.
#include "cache.hpp"
#include "decoder.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using namespace infinilm::models::deepseek_v4;

int main() {
    c10::InferenceMode guard;
    at::manual_seed(17);
    nlohmann::json cfg = {
        {"head_dim", 32}, {"qk_rope_head_dim", 8}, {"o_groups", 1}, {"o_lora_rank", 32}, {"sliding_window", 7}, {"rms_norm_eps", 1e-6}, {"compress_ratios", {0, 4, 128}}, {"index_topk", 512}, {"index_head_dim", 32}, {"index_n_heads", 1}, {"rope_theta", 10000}, {"compress_rope_theta", 160000}, {"rope_scaling", {{"factor", 16}, {"beta_fast", 32}, {"beta_slow", 1}, {"original_max_position_embeddings", 65536}}}};
    ChunkRotary rotary{0};
    at::Tensor compressed_phase;
    for (int layer = 0; layer < 3; ++layer) {
        const int ratio = cfg.at("compress_ratios").at(layer);
        const auto prefix = "layers." + std::to_string(layer) + ".attn.";
        std::unordered_map<std::string, at::Tensor> weights;
        for (const auto *name : {"wq_a", "wq_b", "wkv", "wo_a", "wo_b"}) {
            weights[prefix + name + ".weight"] = at::randint(-16, 16, {32, 32}, at::kChar);
            weights[prefix + name + ".weight_scale"] = at::full({32, 1}, 0.02f);
        }
        weights[prefix + "attn_sink"] = at::ones({1});
        weights[prefix + "q_norm.weight"] = weights[prefix + "kv_norm.weight"] = at::ones({32}, at::kBFloat16);
        if (ratio) {
            const auto width = ratio == 4 ? 64 : 32;
            for (const auto *name : {"compressor.", "indexer.compressor."}) {
                weights[prefix + name + "wkv.weight"] = at::randn({width, 32}, at::kBFloat16);
                weights[prefix + name + "wgate.weight"] = at::randn({width, 32}, at::kBFloat16);
                weights[prefix + name + "ape"] = at::randn({ratio, width});
                weights[prefix + name + "norm.weight"] = at::ones({32}, at::kBFloat16);
            }
        }
        if (ratio == 4) {
            // Force cutoff ties. A single-token chunk must gather the same
            // earliest three keys as dense masked attention on the full input.
            cfg["index_topk"] = 3;
            weights[prefix + "indexer.wq_b.weight"] = weights.at(prefix + "wq_b.weight");
            weights[prefix + "indexer.wq_b.weight_scale"] = weights.at(prefix + "wq_b.weight_scale");
            weights[prefix + "indexer.weights_proj.weight"] = at::zeros({1, 32}, at::kBFloat16);
        }
        const Context ctx{cfg, 0, 1, [&](const std::string &name) { return weights.at(name); }};
        auto x = at::randn({256, 32}, at::kBFloat16);
        LayerCache all, cache;
        const auto expected = attention(ctx, x, layer, all, 0);
        // Share a full chunk across plain, ratio-4 and ratio-128 layers.
        LayerCache shared;
        const auto actual = attention(ctx, x, layer, shared, rotary);
        TORCH_CHECK(at::equal(actual.view(at::kShort), expected.view(at::kShort)));
        TORCH_CHECK(at::equal(shared.window.view(at::kShort), all.window.view(at::kShort)));
        if (ratio == 4) {
            compressed_phase = rotary.compressed.forward;
            TORCH_CHECK(shared.indexer.freq.is_same(shared.freq));
            TORCH_CHECK(!compressed_phase.is_same(rotary.plain.forward));
        } else if (ratio == 128) {
            TORCH_CHECK(rotary.compressed.forward.is_same(compressed_phase));
        }
        std::vector<at::Tensor> chunks;
        for (const int end : {1, 3, 4, 7, 8, 15, 16, 17, 125, 127, 128, 129, 255, 256}) {
            auto input = x.slice(0, cache.length, end).clone();
            chunks.push_back(attention(ctx, input, layer, cache, cache.length));
            input.zero_(); // Remaining compressor rows must own their storage.
            TORCH_CHECK(cache.length == end && cache.window.size(0) == std::min(end, 7));
            if (ratio) {
                const auto &c = cache.compressor;
                TORCH_CHECK((c.keys.defined() ? c.keys.size(0) : 0) == end / ratio);
                const int keep = end % ratio + (ratio == 4 && end >= 4 ? 4 : 0);
                TORCH_CHECK((c.tail.defined() ? c.tail.size(0) : 0) == keep);
            }
        }
        const auto reference = expected.to(at::kFloat);
        const auto error = at::cat(chunks).to(at::kFloat) - reference;
        TORCH_CHECK(error.norm().item<float>() <= 0.01f * reference.norm().item<float>());
        const auto prior = cache.window;
        weights.erase(prefix + "wo_b.weight");
        try {
            attention(ctx, x.slice(0, 0, 4), layer, cache, cache.length);
            TORCH_CHECK(false, "Missing final projection should fail");
        } catch (const std::out_of_range &) {
            TORCH_CHECK(cache.length == 256 && cache.window.is_same(prior));
        }
    }
}
