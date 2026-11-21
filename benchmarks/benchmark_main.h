// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_BENCHMARK_MAIN_H_
#define GPR_BENCHMARK_MAIN_H_

// The pinned header is the copy that belongs to the linked library.
// BENCHMARK_MAIN in benchmark 1.9 calls MaybeReenterWithoutASLR, which
// 1.8 does not export, so the entry point below is the one both export.
#include "benchmark_pinned.h"
inline int gprBenchmarkMain(int argc, char** argv)
{
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}

#endif
