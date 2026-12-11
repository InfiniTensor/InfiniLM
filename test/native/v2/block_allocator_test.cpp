#include "v2/scheduler/block_allocator.hpp"

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>

int main() {
    infinilm::v2::BlockAllocator allocator(3);
    std::vector<std::int32_t> first;
    assert(allocator.allocate(2, first));
    assert(first.size() == 2 && allocator.free_count() == 1);

    std::vector<std::int32_t> rejected;
    assert(!allocator.allocate(2, rejected));
    assert(rejected.empty() && allocator.free_count() == 1);

    allocator.retain(first[0]);
    assert(allocator.refcount(first[0]) == 2);
    allocator.release(first[0]);
    assert(allocator.free_count() == 1);
    allocator.release_all(first);
    assert(first.empty() && allocator.free_count() == 3);

    bool double_release_rejected = false;
    try {
        allocator.release(0);
    } catch (const std::logic_error &) {
        double_release_rejected = true;
    }
    assert(double_release_rejected);

    std::vector<std::int32_t> all;
    assert(allocator.allocate(3, all));
    assert(allocator.free_count() == 0);
    allocator.release_all(all);
    assert(allocator.free_count() == 3);

    {
        auto pending = allocator.reserve(2);
        assert(pending.has_value() && pending->size() == 2);
        assert(allocator.free_count() == 1);
    }
    assert(allocator.free_count() == 3);

    auto committed = allocator.reserve(2);
    assert(committed.has_value());
    std::vector<std::int32_t> request_blocks;
    committed->commit_into(request_blocks);
    assert(request_blocks.size() == 2 && allocator.free_count() == 1);
    allocator.release_all(request_blocks);
    assert(allocator.free_count() == 3);
}
