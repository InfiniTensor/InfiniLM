#include "../../../csrc/config/model_config.hpp"
#include "../../../csrc/global_state/global_state.hpp"
#include "../../../csrc/models/qwen3_moe/qwen3_moe_experts.hpp"

#include <cassert>
#include <numeric>

int main() {
    using namespace infinicore;
    auto cpu = Device::cpu();
    infinilm::engine::distributed::RankInfo rank(cpu);
    rank.tp_size = 2;
    rank.tp_rank = 1;
    infinilm::global_state::initialize_model_parallel(rank);
    auto config = std::make_shared<infinilm::config::ModelConfig>(nlohmann::json{
        {"hidden_size", 3}, {"moe_intermediate_size", 4}, {"num_experts", 2}, {"num_experts_per_tok", 1}, {"torch_dtype", "bfloat16"}});
    infinilm::models::qwen3_moe::Qwen3MoeExperts experts(config, cpu, true);
    auto params = experts.state_dict();
    assert(params.size() == 12);

    // Distinct gate/up values catch alias and packed stride mistakes.
    auto load = [&](const std::string &key, const Shape &shape, int first) {
        auto weight = Tensor::empty(shape, DataType::I8, cpu);
        std::iota(reinterpret_cast<int8_t *>(weight->data()), reinterpret_cast<int8_t *>(weight->data()) + weight->numel(), first);
        auto scale = Tensor::empty({shape[1], 1}, DataType::F32, cpu);
        std::iota(reinterpret_cast<float *>(scale->data()), reinterpret_cast<float *>(scale->data()) + scale->numel(), first);
        params.at(key + ".weight").load(weight);
        params.at(key + ".weight_scale").load(scale);
    };
    load("1.gate_proj", {3, 4}, 0);
    load("1.up_proj", {3, 4}, 20);
    load("1.down_proj", {4, 3}, 40);
    for (const auto &name : {"1.gate_proj", "1.up_proj", "1.down_proj"}) {
        const std::string prefix(name);
        auto weight = params.at(prefix + ".weight")->contiguous();
        auto scale = params.at(prefix + ".weight_scale");
        const bool down = prefix == "1.down_proj";
        const int start = down ? 40 : (prefix == "1.up_proj" ? 20 : 0);
        assert(weight->numel() == 6 && scale->numel() == (down ? 3 : 2));
        for (size_t i = 0; i < weight->numel(); ++i) {
            const auto offset = down ? 6 + i : (i / 2) * 4 + 2 + i % 2;
            assert(reinterpret_cast<int8_t *>(weight->data())[i] == start + offset);
        }
        for (size_t i = 0; i < scale->numel(); ++i) {
            assert(reinterpret_cast<float *>(scale->data())[i] == start + (down ? 0 : 2) + i);
        }
    }
}
