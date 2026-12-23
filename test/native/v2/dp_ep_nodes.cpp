// Hygon transport qualification. No model weights or fake request objects.
#include "../../../csrc/engine/distributed/tcp_rendezvous.hpp"
#include "../../../csrc/v2/scheduler/step_coordinator.hpp"

#include <cstdlib>
#include <future>
#include <hip/hip_runtime.h>
#include <infiniccl/infiniccl.h>
#include <iostream>
#include <string>

namespace {
void check(bool ok, const char *what) {
    if (!ok) {
        std::cerr << "Failure: " << what << std::endl;
        std::_Exit(1); // Do not block unwinding threads with a broken collective.
    }
}

struct Round {
    std::vector<size_t> tokens;
    int prefill;
};

} // namespace

int main(int argc, char **argv) {
    check(argc == 6, "expected host port node local_devices socket_fd");
    int port = std::stoi(argv[2]), node = std::stoi(argv[3]), devices = std::stoi(argv[4]);
    check(devices > 0 && (node == 0 || node == 1), "invalid topology");
    infinilm::v2::StepCoordinator coordinator(2, node, 1, {std::stoi(argv[5])});
    check(hipSetDevice(0) == hipSuccess, "set device");
    infinicclUniqueId uid{};
    if (!node) {
        check(infinicclGetUniqueId(&uid) == infinicclSuccess, "unique id");
    }
    infinilm::engine::distributed::broadcast_rendezvous_payload({argv[1], port, 2, node}, &uid, sizeof(uid));

    const int world = 2 * devices;
    std::vector<infinicclComm_t> comm(devices);
    auto parallel = [devices](auto operation) {
        std::vector<std::future<void>> jobs;
        for (int i = 0; i < devices; ++i) {
            jobs.push_back(std::async(std::launch::async, [&, i] {
                check(hipSetDevice(i) == hipSuccess, "rank device");
                operation(i);
            }));
        }
        for (auto &job : jobs) {
            job.get();
        }
    };
    parallel([&](int i) {
        check(infinicclCommInitRank(&comm[i], world, uid, node * devices + i) == infinicclSuccess, "init rank");
    });
    const Round rounds[] = {{{17, 0}, 0}, {{1, 9}, 1}, {{3, 3}, -1}, {{0, 1}, -1}, {{0, 0}, -1}, {{0, 13}, 1}};
    for (const auto &round : rounds) {
        const auto plan = coordinator.agree({round.tokens[node]}, node == round.prefill);
        check(plan.replica_tokens == round.tokens && plan.has_prefill == (round.prefill >= 0)
                  && plan.total_tokens == round.tokens[0] + round.tokens[1],
              "step mismatch");
        if (plan.total_tokens) {
            parallel([&](int i) {
                const size_t bytes = plan.total_tokens * sizeof(float);
                std::vector<float> host(plan.total_tokens, float(node * devices + i + 1));
                float *data = nullptr;
                check(hipMalloc(&data, bytes) == hipSuccess, "allocate");
                check(hipMemcpy(data, host.data(), bytes, hipMemcpyHostToDevice) == hipSuccess, "upload");
                check(infinicclAllReduce(data, data, plan.total_tokens, infinicclFloat32, infinicclSum, comm[i], nullptr) == infinicclSuccess, "allreduce");
                check(hipMemcpy(host.data(), data, bytes, hipMemcpyDeviceToHost) == hipSuccess, "download");
                for (auto value : host) {
                    check(value == world * (world + 1) / 2, "incorrect rank sum");
                }
                check(hipFree(data) == hipSuccess, "free");
            });
        }
        std::cout << "node=" << node << " world=" << world << " rows=" << plan.total_tokens << " prefill=" << plan.has_prefill << std::endl;
    }
    parallel([&](int i) { check(infinicclCommDestroy(comm[i]) == infinicclSuccess, "destroy"); });
    std::cout << "PASS" << std::endl;
}
