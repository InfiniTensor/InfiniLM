// Standalone four-device numerical check linked against the V2 extension.
#include "runtime/runtime.hpp"
#include "v2/engine/expert_parallel.hpp"
#include <future>
#include <iostream>
#include <numeric>

using namespace infinilm;

namespace {
void check_rank(engine::distributed::RankInfo rank) {
    using runtime::Tensor;
    auto rt = runtime::Runtime::create(rank.device);
    rt->activate();
    rt->enableOwnerDrainFailStop();
    constexpr size_t h = 48;
    const auto dp = static_cast<size_t>(rank.tp_rank / 2);
    v2::ExpertParallel ep{rank, {}, dp, 2, h, runtime::DataType::kFloat32};
    for (const auto &counts : std::vector<std::vector<size_t>>{{1, 0}, {0, 7}, {3, 5}, {16, 16}, {17, 2}}) {
        ep.tokens = counts;
        Tensor partial, residual;
        if (!ep.idle()) {
            partial = Tensor::empty(*rt, {1, counts[dp], h}, ep.dtype);
            residual = Tensor::empty(*rt, partial->shape(), ep.dtype);
            std::vector<float> input(partial->numel()), skip(input.size());
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = 10 * rank.tp_rank + i;
                skip[i] = 100 * (1 + dp) + i;
            }
            rt->memcpyH2D(partial->data(), input.data(), partial->nbytes(), false);
            rt->memcpyH2D(residual->data(), skip.data(), residual->nbytes(), false);
        }
        auto packed = ep.sum_len(*rt, partial, residual);
        std::vector<float> expected;
        for (size_t owner = 0; owner < counts.size(); ++owner) {
            for (size_t i = 0; i < counts[owner] * h; ++i) {
                expected.push_back(110 + 140 * owner + 3 * i);
            }
        }
        std::vector<float> actual(packed->numel());
        rt->memcpyD2H(actual.data(), packed->data(), packed->nbytes());
        auto local = ep.local_rows(packed);
        if (expected != actual || bool(local) != bool(residual) || (local && (local->data() != residual->data() || residual->numel() != counts[dp] * h))) {
            throw std::runtime_error("incorrect packed reduction or local residual");
        }
    }
}
} // namespace

int main() {
    engine::distributed::DistConfig layout(std::vector<int>{0, 1, 2, 3});
    engine::distributed::CommunicationGroup group(layout, runtime::Device::Type::kHygon);
    std::vector<std::future<void>> jobs;
    for (int i = 0; i < group.tp_size(); ++i) {
        jobs.emplace_back(std::async(std::launch::async, [rank = group.get_rank_info(i)] {
            try {
                check_rank(rank);
            } catch (const std::exception &e) {
                std::cerr << e.what() << std::endl;
                std::_Exit(1);
            }
        }));
    }
    for (auto &job : jobs) {
        job.get();
    }
    std::cout << "PASS SUM_LEN: DP2 TP2, 5 layouts, all packed elements" << std::endl;
}
