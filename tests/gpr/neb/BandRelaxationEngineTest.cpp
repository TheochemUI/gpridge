// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/neb/GPNEB.h"
#ifdef USE_RGMIN
#include "../../../gpr/neb/DestLbfgsEngine.h"
#endif

TEST(BandRelaxationEngineTest, InternalLbfgsEngineStartsEmpty)
{
    gpr::neb::detail::InternalLbfgsEngine engine;
    EXPECT_EQ(engine.iteration(), 0);
    EXPECT_EQ(engine.historySize(), 0);
    EXPECT_DOUBLE_EQ(engine.lastCurvatureScale(), 0.0);
    engine.reset();
    EXPECT_EQ(engine.iteration(), 0);
}

TEST(BandRelaxationEngineTest, InternalLbfgsEngineIsBandRelaxationEngine)
{
    gpr::neb::detail::InternalLbfgsEngine engine;
    gpr::neb::detail::BandRelaxationEngine* base = &engine;
    EXPECT_EQ(base->iteration(), 0);
    base->reset();
    EXPECT_EQ(base->historySize(), 0);
}

#ifdef USE_RGMIN
TEST(BandRelaxationEngineTest, DestLbfgsEngineIsBandRelaxationEngine)
{
    gpr::neb::detail::DestLbfgsEngine engine(20);
    gpr::neb::detail::BandRelaxationEngine* base = &engine;
    EXPECT_EQ(base->iteration(), 0);
    base->reset();
    EXPECT_EQ(base->iteration(), 0);
}
#endif
