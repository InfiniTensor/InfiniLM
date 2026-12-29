// CPU-only inputs. Link against the optional DeepSeek V4 ATen library.
#include "../../csrc/models/deepseek_v4/aten/decoder.hpp"
#include "../../csrc/models/deepseek_v4/aten/indexer.hpp"

#include <unordered_map>

using namespace infinilm::models::deepseek_v4;

int main() {
    const nlohmann::json cfg{
        {"index_n_heads", 2}, {"index_head_dim", 32}, {"index_topk", 2}, {"rms_norm_eps", 1e-6}, {"qk_rope_head_dim", 8}, {"compress_rope_theta", 160000}, {"rope_scaling", {{"original_max_position_embeddings", 65536}, {"beta_fast", 32}, {"beta_slow", 1}, {"factor", 16}}}};
    const std::string p = "layers.2.attn.indexer.";
    std::unordered_map<std::string, at::Tensor> weights;
    const Context ctx{cfg, 0, 1, [&](const std::string &key) { return weights.at(key); }};
    auto bf16 = at::TensorOptions().dtype(at::kBFloat16);
    auto q = weights[p + "wq_b.weight"] = at::zeros({64, 32}, at::kChar);
    weights[p + "wq_b.weight_scale"] = at::ones({64, 1});
    q[0][0] = q[33][0] = 1;
    auto head = weights[p + "weights_proj.weight"] = at::zeros({2, 32}, bf16);
    head[0][0] = 1;
    head[1][0] = -1;
    weights[p + "compressor.ape"] = at::zeros({4, 64});
    weights[p + "compressor.norm.weight"] = at::ones({32}, bf16);
    weights[p + "compressor.wgate.weight"] = at::zeros({64, 32}, bf16);
    auto kv = weights[p + "compressor.wkv.weight"] = at::zeros({64, 32}, bf16);
    kv[32][1] = kv[33][2] = 1;

    // Four keys give positive, zero (ReLU), negative and positive logits.
    // Their nonzero coordinates are outside the rotary tail.
    auto x = at::zeros({16, 32}, bf16);
    x.select(1, 0).fill_(1);
    x.slice(0, 0, 4).select(1, 1).fill_(1);
    x.slice(0, 4, 8).select(1, 1).fill_(-1);
    x.slice(0, 8, 12).select(1, 2).fill_(1);
    x.slice(0, 12, 16).select(1, 1).fill_(1);
    auto qa = at::zeros_like(x);
    qa.select(1, 0).fill_(127);
    const auto expected = at::zeros({16, 4}, at::kBool);
    expected.slice(0, 3).select(1, 0).fill_(true);
    expected.slice(0, 7, 15).select(1, 1).fill_(true);
    expected[15][3] = true;

    IndexerCache one, split;
    TORCH_CHECK(at::equal(index_mask(ctx, x, qa, 2, one, 0), expected));
    int64_t past = 0;
    for (int64_t len : {3, 6, 4, 2, 1}) {
        const auto mask = index_mask(ctx, x.narrow(0, past, len), qa.narrow(0, past, len), 2, split, past);
        TORCH_CHECK(at::equal(mask, expected.narrow(0, past, len).slice(1, 0, (past + len) / 4)));
        past += len;
    }
    TORCH_CHECK(at::equal(one.compressed.keys, split.compressed.keys));

    // Incremental decoding sees all completed blocks, including the one
    // finished by the current token. Check both sides of the top-k cutoff.
    IndexerCache decode;
    for (int64_t i = 0; i < x.size(0); ++i) {
        const auto mask = index_mask(ctx, x.narrow(0, i, 1), qa.narrow(0, i, 1), 2, decode, i);
        TORCH_CHECK(at::equal(mask, expected.narrow(0, i, 1).slice(1, 0, (i + 1) / 4)));
    }

    // Equal scores at the cutoff must not depend on the number of future columns.
    head.zero_();
    IndexerCache ties;
    expected[15][1] = true;
    expected[15][3] = false;
    TORCH_CHECK(at::equal(index_mask(ctx, x, qa, 2, ties, 0), expected));
}
