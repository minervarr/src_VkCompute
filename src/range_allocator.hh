// SPDX-License-Identifier: AGPL-3.0-only
// RangeAllocator: sub-allocates offsets inside one block of memory. Pure logic (no Vulkan), so it is
// unit-tested without a GPU. Best-fit over free ranges kept in two ordered maps (by size and by offset):
// O(log n) per operation in the common case, and neighbours are coalesced on free, so after everything
// is freed the block is again ONE free range (no permanent fragmentation).
#pragma once
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <utility>

namespace vkc {

class RangeAllocator {
public:
    static constexpr std::uint64_t npos = ~0ull;

    explicit RangeAllocator(std::uint64_t size) : size_(size) { add_free(0, size); }

    std::uint64_t size() const { return size_; }
    std::uint64_t used() const { return used_; }
    bool empty() const { return used_ == 0; }
    std::size_t free_range_count() const { return by_off_.size(); }
    std::uint64_t largest_free() const { return by_size_.empty() ? 0 : std::prev(by_size_.end())->first; }

    // Returns the offset of `size` bytes aligned to `align` (power of two), or npos if none fits.
    std::uint64_t allocate(std::uint64_t size, std::uint64_t align) {
        if (size == 0) size = 1;
        if (align == 0) align = 1;
        for (auto it = by_size_.lower_bound(std::make_pair(size, std::uint64_t{0})); it != by_size_.end(); ++it) {
            const std::uint64_t len = it->first, off = it->second;
            const std::uint64_t a = (off + align - 1) & ~(align - 1);
            if (a + size > off + len) continue;
            remove_free(off, len);
            if (a > off) add_free(off, a - off);
            if (a + size < off + len) add_free(a + size, off + len - (a + size));
            used_ += size;
            return a;
        }
        return npos;
    }

    // `size` must be the same value passed to allocate().
    void free(std::uint64_t off, std::uint64_t size) {
        if (size == 0) size = 1;
        used_ -= size;
        auto next = by_off_.lower_bound(off);
        if (next != by_off_.end() && off + size == next->first) {  // merge with the following range
            const std::uint64_t nlen = next->second;
            remove_free(next->first, nlen);
            size += nlen;
        }
        next = by_off_.lower_bound(off);
        if (next != by_off_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == off) {  // merge with the preceding range
                const std::uint64_t poff = prev->first, plen = prev->second;
                remove_free(poff, plen);
                off = poff;
                size += plen;
            }
        }
        add_free(off, size);
    }

private:
    void add_free(std::uint64_t off, std::uint64_t len) { by_off_[off] = len; by_size_.insert(std::make_pair(len, off)); }
    void remove_free(std::uint64_t off, std::uint64_t len) { by_off_.erase(off); by_size_.erase(std::make_pair(len, off)); }

    std::uint64_t size_, used_ = 0;
    std::map<std::uint64_t, std::uint64_t> by_off_;                       // offset -> length
    std::set<std::pair<std::uint64_t, std::uint64_t>> by_size_;           // (length, offset)
};

}  // namespace vkc
