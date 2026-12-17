#include "runtime/memory.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
using namespace infinilm::runtime;

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void run() {
    require(std::getenv("INFINILM_ASCEND_PARAMETER_BLOCKS") != nullptr,
            "Set INFINILM_ASCEND_PARAMETER_BLOCKS=1 for this test");
    auto rt = Runtime::create(Device{Device::Type::kAscend, 0});
    rt->activate();
    std::weak_ptr<Runtime> owner = rt;
    constexpr size_t minimum = 64U << 10;
    constexpr size_t maximum = 8U << 20;
    std::vector<std::shared_ptr<Memory>> parts;

    // Span multiple backing blocks, including non-aligned parameter lengths.
    for (size_t i = 0; i < 20; ++i) {
        const size_t size = i == 0 ? minimum : (i % 4 == 1 ? maximum - 37 : maximum);
        auto part = rt->allocateParameterMemory(size);
        require(part->size() == size && part->allocation_owner() == rt && !part->is_graph_pinnable(),
                "Invalid parameter slice");
        const auto address = reinterpret_cast<uintptr_t>(part->data());
        require(address % 512 == 0, "Unaligned parameter");
        if (i == 1) {
            require(address == reinterpret_cast<uintptr_t>(parts[0]->data()) + minimum + 512,
                    "First two parameters did not share a block");
        }
        for (const auto &other : parts) {
            const auto base = reinterpret_cast<uintptr_t>(other->data());
            require(base + other->size() + 32 <= address || address + size + 32 <= base,
                    "Overlapping parameter slices");
        }
        std::vector<unsigned char> payload(size, static_cast<unsigned char>(i + 1));
        rt->memcpyH2D(part->data(), payload.data(), size, false);
        parts.push_back(part);
    }

    // Drop adjacent owners and exercise both sides of the size cutoff.
    for (size_t i = 1; i < parts.size(); i += 2) {
        parts[i].reset();
    }
    for (size_t size : {minimum - 1, maximum + 1}) {
        auto direct = rt->allocateParameterMemory(size);
        require(direct->size() == size && direct->allocation_owner() == rt, "Invalid direct allocation");
    }
    for (size_t i = 0; i < parts.size(); i += 2) {
        std::vector<unsigned char> data(parts[i]->size());
        rt->memcpyD2H(data.data(), parts[i]->data(), data.size());
        require(std::all_of(data.begin(), data.end(), [i](unsigned char b) { return b == i + 1; }),
                "Live parameter changed when its neighbors were released");
    }
    rt.reset();
    require(!owner.expired(), "Live parameter lost its runtime");
    parts.clear();
    require(owner.expired(), "Backing allocation created an ownership cycle");
}
} // namespace

int main() {
    try {
        run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "ascend_parameter_blocks_test: %s\n", error.what());
        return 1;
    }
    std::puts("ascend_parameter_blocks_test: PASS");
    return 0;
}
