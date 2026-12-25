// Run on an initialized graph-capable Ascend device.
#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>

namespace {
namespace rt = infini::rt::runtime;
using Call = infinilm::execution::graph::RecordedCall;
using Device = infinilm::runtime::Device;
using Runtime = infinilm::runtime::Runtime;

void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("graph stream assertion failed");
    }
}

void check_replay(Runtime &owner, rt::Stream borrowed, void *data) {
    auto stream = borrowed ? borrowed : owner.stream();
    owner.startGraphRecording(true);
    owner.addGraphOperator(std::make_shared<Call>([stream, data] {
        require(rt::MemsetAsync(data, 13, 512, stream) == rt::kSuccess);
    },
                                                  true, false, borrowed));
    auto graph = owner.stopGraphRecording();
    require(graph->execution_report().device_graph_segments == 1);
    for (int i = 0; i < 2; ++i) {
        require(rt::MemsetAsync(data, 0, 512, owner.stream()) == rt::kSuccess);
        graph->run();
        owner.syncStream();
        unsigned char value[512]{};
        require(rt::Memcpy(value, data, sizeof(value), rt::kMemcpyDeviceToHost) == rt::kSuccess);
        require(value[0] == 13 && value[511] == 13);
    }
}

void run() {
    auto owner = Runtime::create(Device{Device::Type::kAscend, 0});
    owner->activate();
    rt::Stream borrowed = nullptr;
    void *data = nullptr;
    require(rt::StreamCreate(&borrowed) == rt::kSuccess);
    require(rt::Malloc(&data, 512) == rt::kSuccess);
    owner->startGraphRecording(true);
    owner->addGraphOperator(std::make_shared<Call>([] {}, true, false, borrowed));
    owner->addGraphOperator(std::make_shared<Call>([] {}, true));
    bool rejected = false;
    try {
        owner->stopGraphRecording();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected);
    check_replay(*owner, nullptr, data);
    check_replay(*owner, borrowed, data);
    require(rt::StreamDestroy(borrowed) == rt::kSuccess);
    require(rt::Free(data) == rt::kSuccess);
}
} // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
