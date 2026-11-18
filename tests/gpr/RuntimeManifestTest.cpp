// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <string>

#include "gpr/RuntimeManifest.h"

TEST(RuntimeManifest, CanonicalRecordIsDeterministic)
{
    const std::string first = gpr::runtime::manifestJson();
    const std::string first_hash = gpr::runtime::manifestSha256();
    const std::string second = gpr::runtime::manifestJson();
    const std::string second_hash = gpr::runtime::manifestSha256();

    EXPECT_EQ(first, second);
    EXPECT_EQ(first_hash, second_hash);
    EXPECT_EQ(first_hash.size(), 64U);
    EXPECT_NE(first.find("\"sha256\":\"" + first_hash + "\""),
              std::string::npos);
}

TEST(RuntimeManifest, ContainsLinkedAndRegisteredComponents)
{
    gpr::runtime::registerComponent(
        {"test-engine", "1.2.3", "oracle", "inprocess", {}, {}, true});
    const auto components = gpr::runtime::components();
    const auto has = [&](const std::string& name) {
        return std::any_of(components.begin(), components.end(),
                           [&](const gpr::runtime::Component& component) {
                               return component.name == name;
                           });
    };

    EXPECT_TRUE(has("gpr_optim"));
    EXPECT_TRUE(has("rgmin"));
    EXPECT_TRUE(has("readcon-core"));
    EXPECT_TRUE(has("readcon-db"));
    EXPECT_TRUE(has("rgpot-core"));
    EXPECT_TRUE(has("test-engine"));
}
