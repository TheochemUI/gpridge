// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "gpr/memory/ScopedHeap.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace {

struct alignas(128) AlignedValue {
    std::array<std::uint64_t, 16> data{};
};

struct CountedValue {
    explicit CountedValue(int& count) : count_(&count) { ++*count_; }
    CountedValue(const CountedValue& other) : CountedValue(*other.count_) {}
    CountedValue(CountedValue&& other) noexcept : CountedValue(*other.count_) {}
    ~CountedValue() { --*count_; }
    int* count_;
};

TEST(ScopedHeapTest, ReturnedContainerRetainsStorageAndAlignment)
{
    auto values = [] {
        gpr::memory::ScopedHeap heap;
        auto result = heap.make_vector<AlignedValue>();
        result.resize(3);
        result[1].data[7] = 42;
        return result;
    }();
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(values.data()) %
                  alignof(AlignedValue),
              0U);
    EXPECT_EQ(values[1].data[7], 42U);
    values.resize(100);
    EXPECT_EQ(values[1].data[7], 42U);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(values.data()) %
                  alignof(AlignedValue),
              0U);
}

TEST(ScopedHeapTest, ReboundAllocatorAndMovedHandlesKeepIndependentContainers)
{
    gpr::memory::ScopedHeap first;
    gpr::memory::ScopedHeap second;
    auto retained = second.make_vector<int>();
    retained.push_back(17);
    auto first_allocator = first.allocator<int>();
    gpr::memory::HeapAllocator<double> rebound(first_allocator);
    EXPECT_EQ(first_allocator, rebound);
    second = std::move(first);
    auto transferred = second.make_vector<int>();
    transferred.push_back(29);
    EXPECT_EQ(transferred.get_allocator(), first_allocator);
    EXPECT_EQ(retained[0], 17);
    EXPECT_EQ(transferred[0], 29);
    auto copied = transferred;
    copied[0] = 31;
    EXPECT_EQ(transferred[0], 29);
    EXPECT_EQ(copied[0], 31);
}

TEST(ScopedHeapTest, ElementDestructorsRunBeforeHeapStorageIsReleased)
{
    int live = 0;
    gpr::memory::ScopedHeap heap;
    {
        auto values = heap.make_vector<CountedValue>();
        values.reserve(4);
        for (int i = 0; i < 4; ++i) values.emplace_back(live);
        EXPECT_EQ(live, 4);
        values.clear();
        EXPECT_EQ(live, 0);
        values.emplace_back(live);
        EXPECT_EQ(live, 1);
    }
    EXPECT_EQ(live, 0);
}

TEST(ScopedHeapTest, AllocationSizeOverflowIsRejected)
{
    gpr::memory::ScopedHeap heap;
    auto allocator = heap.allocator<std::uint64_t>();
    const auto count = std::numeric_limits<std::size_t>::max() /
                          sizeof(std::uint64_t) +
                      1;
    EXPECT_THROW((void)allocator.allocate(count), std::bad_array_new_length);
}

#ifdef USE_MIMALLOC
TEST(ScopedHeapTest, ExplicitAndGlobalAllocationsUseTheSelectedAllocator)
{
    gpr::memory::ScopedHeap heap;
    void* raw = heap.allocate_aligned(1024, 256);
    ASSERT_NE(raw, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(raw) % 256, 0U);
    EXPECT_TRUE(mi_heap_contains(heap.get(), raw));
    void* global = std::malloc(1024);
    ASSERT_NE(global, nullptr);
    EXPECT_TRUE(mi_any_heap_contains(global));
    std::free(global);
}
#endif

}  // namespace
