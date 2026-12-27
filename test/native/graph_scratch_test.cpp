#include "runtime/runtime.hpp"

#include <stdexcept>
#include <thread>

namespace {
using namespace infinilm::runtime;

void require(bool ok) {
    if (!ok) {
        throw std::runtime_error("recorded scratch isolation failed");
    }
}

void test() {
    auto owner = Runtime::create({Device::Type::kCpu, 0});
    owner->startGraphRecording();
    require(!owner->acquireGraphScratch(0));
    auto a = owner->acquireGraphScratch(256);
    require(a == owner->acquireGraphScratch(128));
    auto b = owner->acquireGraphScratch(512);
    require(a != b && a->size() == 256 && b->size() == 512);
    bool refused = false;
    std::thread other([&] {
        try {
            owner->acquireGraphScratch(512);
        } catch (const std::runtime_error &) {
            refused = true;
        }
    });
    other.join();
    require(refused);

    int calls = 0;
    owner->addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
        [b, &calls] {
            b->data()[0] = std::byte{1};
            ++calls;
        },
        false));
    auto first = owner->stopGraphRecording();
    owner->startGraphRecording();
    auto c = owner->acquireGraphScratch(512);
    require(b != c);
    owner->cancelGraphRecording();
    owner->startGraphRecording();
    require(owner->acquireGraphScratch(512) != c);
    owner->cancelGraphRecording();
    std::weak_ptr<Memory> prior = b;
    b.reset();
    first->run();
    require(calls == 1 && !prior.expired());
    first.reset();
    require(prior.expired());
    try {
        owner->acquireGraphScratch(256);
    } catch (const std::logic_error &) {
        return;
    }
    throw std::runtime_error("scratch allocated outside recording");
}
} // namespace

int main() {
    test();
}
