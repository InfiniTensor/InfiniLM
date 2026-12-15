#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../csrc/models/qwen3_moe/ascend_expert_layout.hpp"

#include <cassert>
#include <string>
#include <vector>

using namespace infinilm::layers::moe;
using infinilm::models::qwen3_moe::ascend_expert_layout;

int main() {
    for (size_t shards : {1, 2, 4, 8}) {
        std::vector<int> owners(128 * 1536);
        for (size_t rank = 0; rank < 8; ++rank) {
            const auto layout = ascend_expert_layout({EPBackend::LocalAllReduce, rank, 8}, 128, 1536, std::to_string(shards));
            const auto &p = layout.placement;
            assert(p.local_num_experts == 16 * shards);
            assert(p.local_expert_start == rank / shards * p.local_num_experts);
            assert(layout.shard_rank == rank % shards && layout.shards == shards);
            const auto width = 1536 / layout.shards;
            for (size_t e = p.local_expert_start; e < p.local_expert_end; ++e) {
                for (size_t i = 0; i < width; ++i) {
                    ++owners.at(e * 1536 + layout.shard_rank * width + i);
                }
            }
        }
        for (int n : owners) assert(n == 1);
    }
    auto reject = [](size_t rank, size_t ranks, size_t experts, size_t channels, const char *setting) {
        try {
            ascend_expert_layout({EPBackend::LocalAllReduce, rank, ranks}, experts, channels, setting);
            assert(false);
        } catch (const std::invalid_argument &) {}
    };
    for (auto setting : {"", "0", "3", "2x"}) reject(0, 8, 128, 1536, setting);
    reject(8, 8, 128, 1536, "2");
    reject(0, 0, 128, 1536, "2");
    reject(0, 2, 128, 1536, "4");
    reject(0, 8, 129, 1536, "2");
    reject(0, 8, 128, 1537, "2");
}
