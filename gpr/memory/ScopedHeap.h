// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file ScopedHeap.h
 * @brief RAII wrapper for mimalloc heaps with bulk-destroy semantics.
 *
 * Provides arena-like allocation where individual frees are no-ops and all
 * memory is released when the heap goes out of scope. This is ideal for
 * temporary allocations within a function scope (e.g., gradient calculations).
 *
 * @par Usage
 * @code
 * #include "gpr/memory/ScopedHeap.h"
 *
 * void computeGradients() {
 *     gpr::memory::ScopedHeap heap;
 *     // Vectors using this heap - individual frees are no-ops
 *     std::vector<EigenMatrix, gpr::memory::HeapAllocator<EigenMatrix>> temp(
 *         heap.allocator<EigenMatrix>());
 *     temp.reserve(100);
 *     // ... populate temp ...
 * }  // heap destroyed here - all memory freed in one O(1) operation
 * @endcode
 *
 * @note Only available when building with -Dallocator=mimalloc
 */

#ifndef GPR_MEMORY_SCOPEDHEAP_H_
#define GPR_MEMORY_SCOPEDHEAP_H_

#ifdef USE_MIMALLOC

#include <mimalloc.h>
#include <memory>
#include <vector>

namespace gpr {
namespace memory {

/**
 * @brief STL-compatible allocator using a shared mimalloc heap.
 *
 * When the last allocator referencing a heap is destroyed, the heap is
 * destroyed and all memory freed in bulk. Individual deallocate() calls
 * are no-ops.
 */
template <typename T>
using HeapAllocator = mi_heap_destroy_stl_allocator<T>;

/**
 * @brief RAII wrapper for a mimalloc heap with bulk-destroy semantics.
 *
 * Creates a new heap on construction. When destroyed (or when all allocators
 * derived from it are destroyed), all memory is freed in one operation.
 */
class ScopedHeap {
public:
    ScopedHeap() : heap_(mi_heap_new()) {}

    ~ScopedHeap()
    {
        if (heap_) {
            mi_heap_destroy(heap_);
        }
    }

    // Non-copyable
    ScopedHeap(const ScopedHeap&) = delete;
    ScopedHeap& operator=(const ScopedHeap&) = delete;

    // Movable
    ScopedHeap(ScopedHeap&& other) noexcept : heap_(other.heap_)
    {
        other.heap_ = nullptr;
    }
    ScopedHeap& operator=(ScopedHeap&& other) noexcept
    {
        if (this != &other) {
            if (heap_) mi_heap_destroy(heap_);
            heap_ = other.heap_;
            other.heap_ = nullptr;
        }
        return *this;
    }

    /**
     * @brief Get an allocator that uses this heap.
     *
     * The allocator holds a shared_ptr to the heap, so the heap stays alive
     * as long as any allocator (or container using it) exists.
     */
    template <typename T>
    HeapAllocator<T> allocator() const
    {
        return HeapAllocator<T>(heap_);
    }

    /**
     * @brief Get the underlying heap pointer.
     */
    mi_heap_t* get() const { return heap_; }

    /**
     * @brief Allocate raw memory from this heap.
     */
    void* allocate(size_t size) { return mi_heap_malloc(heap_, size); }

    /**
     * @brief Allocate aligned memory from this heap.
     */
    void* allocate_aligned(size_t size, size_t alignment)
    {
        return mi_heap_malloc_aligned(heap_, size, alignment);
    }

    /**
     * @brief Create a HeapVector using this heap's allocator.
     */
    template <typename T>
    HeapVector<T> make_vector() const;

private:
    mi_heap_t* heap_;
};

/**
 * @brief Convenience typedef for vectors using a scoped heap.
 */
template <typename T>
using HeapVector = std::vector<T, HeapAllocator<T>>;

/**
 * @brief Create a HeapVector with this heap's allocator.
 *
 * This is the preferred way to create vectors that benefit from bulk-destroy
 * semantics. The vector will be freed when the heap is destroyed, and
 * individual element destructor calls become no-ops.
 */
template <typename T>
HeapVector<T> ScopedHeap::make_vector() const
{
    return HeapVector<T>(allocator<T>());
}

}  // namespace memory
}  // namespace gpr

#else  // !USE_MIMALLOC

// Fallback when mimalloc is not enabled - use standard allocators
#include <memory>
#include <vector>

namespace gpr {
namespace memory {

template <typename T>
using HeapAllocator = std::allocator<T>;

// Use explicit allocator type for ABI consistency with mimalloc path
template <typename T>
using HeapVector = std::vector<T, HeapAllocator<T>>;

// Stub ScopedHeap that does nothing when mimalloc is not available
class ScopedHeap {
public:
    template <typename T>
    HeapAllocator<T> allocator() const
    {
        return HeapAllocator<T>();
    }

    template <typename T>
    HeapVector<T> make_vector() const
    {
        return HeapVector<T>();
    }
};

}  // namespace memory
}  // namespace gpr

#endif  // USE_MIMALLOC

#endif  // GPR_MEMORY_SCOPEDHEAP_H_
