#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

namespace infinilm::v2 {

class BlockAllocator {
public:
    class Reservation {
    public:
        Reservation(const Reservation &) = delete;
        Reservation &operator=(const Reservation &) = delete;
        Reservation(Reservation &&other) noexcept;
        Reservation &operator=(Reservation &&other) noexcept;
        ~Reservation();

        void commit_into(std::vector<std::int32_t> &blocks);
        std::size_t size() const { return blocks_.size(); }

    private:
        friend class BlockAllocator;
        Reservation(BlockAllocator *allocator, std::vector<std::int32_t> blocks)
            : allocator_(allocator), blocks_(std::move(blocks)) {}
        void rollback();

        BlockAllocator *allocator_;
        std::vector<std::int32_t> blocks_;
    };

    explicit BlockAllocator(std::size_t num_blocks);

    std::optional<Reservation> reserve(std::size_t count);
    bool allocate(std::size_t count, std::vector<std::int32_t> &blocks);
    void retain(std::int32_t block);
    void release(std::int32_t block);
    void release_all(std::vector<std::int32_t> &blocks);

    std::size_t free_count() const { return free_blocks_.size(); }
    std::size_t capacity() const { return refcounts_.size(); }
    std::size_t refcount(std::int32_t block) const;

private:
    std::vector<std::size_t> refcounts_;
    std::deque<std::int32_t> free_blocks_;
};

} // namespace infinilm::v2
