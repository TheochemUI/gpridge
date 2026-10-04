// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_MEMORY_SCOPEDHEAP_H_
#define GPR_MEMORY_SCOPEDHEAP_H_

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef USE_MIMALLOC
#include <mimalloc.h>
#endif

namespace gpr::memory {

#ifdef USE_MIMALLOC
namespace detail {

inline std::shared_ptr<mi_heap_t> makeHeap()
{
    auto* heap = mi_heap_new();
    if (!heap) throw std::bad_alloc();
    return {heap, mi_heap_destroy};
}

}  // namespace detail

class ScopedHeap;

// Container copies and allocator rebindings share ownership of the heap.
// Individual buffers stay allocated until the last owner releases the heap;
// containers still run every element destructor and own nested allocations.
template <typename T>
class HeapAllocator {
public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using is_always_equal = std::false_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;

    HeapAllocator() : heap_(detail::makeHeap()) {}

    template <typename U>
    HeapAllocator(const HeapAllocator<U>& other) noexcept : heap_(other.heap_)
    {
    }

    [[nodiscard]] T* allocate(std::size_t count)
    {
        if (count > max_size()) throw std::bad_array_new_length();
        if (!heap_) throw std::bad_alloc();
        auto* memory = mi_heap_malloc_aligned(heap_.get(), count * sizeof(T),
                                              alignof(T));
        if (!memory) throw std::bad_alloc();
        return static_cast<T*>(memory);
    }

    void deallocate(T*, std::size_t) noexcept {}

    std::size_t max_size() const noexcept
    {
        return std::numeric_limits<std::size_t>::max() / sizeof(T);
    }

    template <typename U>
    bool operator==(const HeapAllocator<U>& other) const noexcept
    {
        return heap_.get() == other.heap_.get();
    }

    template <typename U>
    bool operator!=(const HeapAllocator<U>& other) const noexcept
    {
        return !(*this == other);
    }

private:
    explicit HeapAllocator(std::shared_ptr<mi_heap_t> heap) noexcept
        : heap_(std::move(heap))
    {
    }

    std::shared_ptr<mi_heap_t> heap_;
    template <typename U>
    friend class HeapAllocator;
    friend class ScopedHeap;
};
#else
template <typename T>
using HeapAllocator = std::allocator<T>;
#endif

template <typename T>
using HeapVector = std::vector<T, HeapAllocator<T>>;

// Raw allocations belong to the heap. Allocators and containers retain shared
// ownership, so their storage can outlive this handle. Bulk destruction frees
// buffer storage; it does not replace C++ element or nested-object destruction.
class ScopedHeap {
public:
#ifdef USE_MIMALLOC
    ScopedHeap() : heap_(detail::makeHeap()) {}
#else
    ScopedHeap() = default;
#endif
    ScopedHeap(const ScopedHeap&) = delete;
    ScopedHeap& operator=(const ScopedHeap&) = delete;
    ScopedHeap(ScopedHeap&&) noexcept = default;
    ScopedHeap& operator=(ScopedHeap&&) noexcept = default;

    template <typename T>
    HeapAllocator<T> allocator() const
    {
#ifdef USE_MIMALLOC
        if (!heap_) throw std::bad_alloc();
        return HeapAllocator<T>(heap_);
#else
        return HeapAllocator<T>();
#endif
    }

    template <typename T>
    HeapVector<T> make_vector() const
    {
        return HeapVector<T>(allocator<T>());
    }

#ifdef USE_MIMALLOC
    mi_heap_t* get() const noexcept { return heap_.get(); }

    void* allocate(std::size_t size)
    {
        if (!heap_) throw std::bad_alloc();
        return mi_heap_malloc(heap_.get(), size);
    }

    void* allocate_aligned(std::size_t size, std::size_t alignment)
    {
        if (!heap_) throw std::bad_alloc();
        return mi_heap_malloc_aligned(heap_.get(), size, alignment);
    }

private:
    std::shared_ptr<mi_heap_t> heap_;
#endif
};

}  // namespace gpr::memory

#endif  // GPR_MEMORY_SCOPEDHEAP_H_
