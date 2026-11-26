#include "block_allocator.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace infinilm::v2 {

BlockAllocator::BlockAllocator(std::size_t num_blocks) : refcounts_(num_blocks, 0) {
    if (num_blocks > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("V2 block pool exceeds int32 block IDs");
    }
    for (std::size_t block = 0; block < num_blocks; ++block) {
        free_blocks_.push_back(static_cast<std::int32_t>(block));
    }
}

BlockAllocator::Reservation::Reservation(Reservation &&other) noexcept
    : allocator_(std::exchange(other.allocator_, nullptr)), blocks_(std::move(other.blocks_)) {}

BlockAllocator::Reservation &BlockAllocator::Reservation::operator=(Reservation &&other) noexcept {
    if (this != &other) {
        rollback();
        allocator_ = std::exchange(other.allocator_, nullptr);
        blocks_ = std::move(other.blocks_);
    }
    return *this;
}

BlockAllocator::Reservation::~Reservation() {
    rollback();
}

void BlockAllocator::Reservation::rollback() {
    if (allocator_ != nullptr) {
        allocator_->release_all(blocks_);
        allocator_ = nullptr;
    }
}

void BlockAllocator::Reservation::commit_into(std::vector<std::int32_t> &blocks) {
    if (allocator_ == nullptr) {
        throw std::logic_error("V2 block reservation was already committed");
    }
    blocks.reserve(blocks.size() + blocks_.size());
    blocks.insert(blocks.end(), blocks_.begin(), blocks_.end());
    allocator_ = nullptr;
    blocks_.clear();
}

std::optional<BlockAllocator::Reservation> BlockAllocator::reserve(std::size_t count) {
    std::vector<std::int32_t> blocks;
    if (!allocate(count, blocks)) {
        return std::nullopt;
    }
    return Reservation(this, std::move(blocks));
}

bool BlockAllocator::allocate(std::size_t count, std::vector<std::int32_t> &blocks) {
    if (count > free_blocks_.size()) {
        return false;
    }
    blocks.reserve(blocks.size() + count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto block = free_blocks_.front();
        free_blocks_.pop_front();
        refcounts_[block] = 1;
        blocks.push_back(block);
    }
    return true;
}

std::size_t BlockAllocator::refcount(std::int32_t block) const {
    if (block < 0 || static_cast<std::size_t>(block) >= refcounts_.size()) {
        throw std::out_of_range("V2 block ID is out of range");
    }
    return refcounts_[block];
}

void BlockAllocator::retain(std::int32_t block) {
    if (refcount(block) == 0) {
        throw std::logic_error("V2 cannot retain a free block");
    }
    ++refcounts_[block];
}

void BlockAllocator::release(std::int32_t block) {
    if (refcount(block) == 0) {
        throw std::logic_error("V2 block released twice");
    }
    if (--refcounts_[block] == 0) {
        free_blocks_.push_back(block);
    }
}

void BlockAllocator::release_all(std::vector<std::int32_t> &blocks) {
    for (const auto block : blocks) {
        release(block);
    }
    blocks.clear();
}

} // namespace infinilm::v2
