#include "../../../csrc/models/deepseek_v4/deepseek_v4_runtime.hpp"

#include <cassert>

using infinilm::models::deepseek_v4::RopePositions;

int main() {
    const auto cpu = infinicore::Device::cpu();
    const RopePositions main_positions({5, 6, 0, 0, 1023});
    const auto kv = main_positions.indices(1, cpu);
    const auto q = main_positions.indices(8, cpu);
    for (int layer = 0; layer < 43; ++layer) {
        assert(main_positions.indices(8, cpu)->data() == q->data());
        assert(main_positions.indices(1, cpu)->data() == kv->data());
        assert(main_positions.indices(8, cpu)->data() == q->data());
    }

    auto check = [&](const RopePositions &positions, size_t heads) {
        const auto indices = positions.indices(heads, cpu);
        assert(indices->dtype() == infinicore::DataType::I64);
        assert(indices->ndim() == 1 && indices->numel() == positions.host.size() * heads);
        const auto *data = reinterpret_cast<const int64_t *>(indices->data());
        for (size_t i = 0; i < indices->numel(); ++i) {
            assert(data[i] == positions.host[i / heads]);
        }
    };
    check(main_positions, 1);
    check(main_positions, 8);
    check(main_positions, 3);
    check(main_positions, 8);
    const RopePositions draft({6, 7, 1, 1, 1024});
    check(draft, 1);
    check(draft, 8);
    check(main_positions, 8);
}
