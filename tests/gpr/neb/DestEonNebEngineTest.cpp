// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../../../gpr/neb/DestEonNebEngine.h"
#include "../../../gpr/neb/EonRelaxClient.h"
#include "../../../gpr/neb/GPNEB.h"

namespace {

class InteriorBand : public gpr::neb::detail::GlobalLBFGSObjective {
public:
    explicit InteriorBand(Eigen::VectorXd x) : x_(std::move(x)) {}

    [[nodiscard]] Eigen::VectorXd positions() const override { return x_; }
    [[nodiscard]] Eigen::VectorXd force() const override { return -x_; }
    void setPositions(const Eigen::VectorXd& positions) override
    {
        x_ = positions;
    }
    bool refresh(bool) override { return true; }
    [[nodiscard]] Eigen::Index imageDof() const override { return 3; }

private:
    Eigen::VectorXd x_;
};

struct HarmonicCtx {
    long calls = 0;
    std::vector<int64_t> image_ids;
};

int harmonicSurface(void* user, eon_relax_surface_request_t* req)
{
    auto* ctx = static_cast<HarmonicCtx*>(user);
    ++ctx->calls;
    const long n_images = static_cast<long>(req->n_images);
    const long n_atoms = static_cast<long>(req->n_atoms);
    for (long s = 0; s < n_images; ++s) {
        if (req->image_ids != nullptr) {
            ctx->image_ids.push_back(req->image_ids[s]);
        }
        const double* p = req->positions + s * 3 * n_atoms;
        double* f = req->forces + s * 3 * n_atoms;
        double e = 0.0;
        for (long a = 0; a < n_atoms; ++a) {
            const double x = p[3 * a];
            const double y = p[3 * a + 1];
            const double z = p[3 * a + 2];
            e += 0.5 * (x * x + y * y + z * z);
            f[3 * a] = -x;
            f[3 * a + 1] = -y;
            f[3 * a + 2] = -z;
        }
        req->energies[s] = e;
        if (req->variances != nullptr) req->variances[s] = 0.0;
    }
    return 0;
}

void packHarmonicBand(std::vector<double>& pos, std::vector<double>& boxes,
                      std::vector<int32_t>& z, long n_images)
{
    pos.assign(static_cast<std::size_t>(n_images * 3), 0.0);
    boxes.assign(static_cast<std::size_t>(n_images * 9), 0.0);
    z.assign(1, 1);
    for (long im = 0; im < n_images; ++im) {
        const double t =
            static_cast<double>(im) / static_cast<double>(n_images - 1);
        pos[static_cast<std::size_t>(im * 3)] = 0.3 - 0.6 * t;
        double* b = boxes.data() + im * 9;
        b[0] = 10.0;
        b[4] = 10.0;
        b[8] = 10.0;
    }
}

bool tryLoadDest(gpr::neb::EonRelaxClient*& out, std::string& why)
{
    const char* path = std::getenv("GPR_EON_RELAX_ENGINE");
    if (path == nullptr) {
        why = "GPR_EON_RELAX_ENGINE not set";
        return false;
    }
    static gpr::neb::EonRelaxClient client;
    if (!client.loaded() && !client.load(path)) {
        why = client.lastMessage();
        return false;
    }
    if (!client.created() && !client.create()) {
        why = client.lastMessage();
        return false;
    }
    out = &client;
    return true;
}

}  // namespace

TEST(DestEonNebEngineTest, ProductionGpnebConstructsInternalLbfgs)
{
    const std::string path =
        std::string(__FILE__) + "/../../../gpr/neb/GPNEB.cpp";
    std::ifstream in(path);
    if (!in) {
        in.open("../../../gpr/neb/GPNEB.cpp");
    }
    ASSERT_TRUE(in.good()) << "cannot read GPNEB.cpp from " << path;
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("InternalLbfgsEngine band_optimizer"), std::string::npos);
    EXPECT_EQ(src.find("DestEonNebEngine"), std::string::npos);
}

TEST(DestEonNebEngineTest, IsBandRelaxationEngine)
{
    gpr::neb::detail::DestEonNebEngine engine;
    gpr::neb::detail::BandRelaxationEngine* base = &engine;
    EXPECT_EQ(base->iteration(), 0);
    base->reset();
    EXPECT_EQ(base->historySize(), 0);
}

TEST(DestEonNebEngineTest, BindRefusesAShortBand)
{
    gpr::neb::detail::DestEonNebEngine engine;
    gpr::neb::EonRelaxClient client;
    eon_relax_band_t band{};
    band.n_images = 2;
    band.n_atoms = 1;
    EXPECT_FALSE(engine.bind(client, band, harmonicSurface, nullptr));
}

TEST(DestEonNebEngineTest, OneStepMovesInteriorsAndKeepsEndpoints)
{
    gpr::neb::EonRelaxClient* client = nullptr;
    std::string why;
    if (!tryLoadDest(client, why)) GTEST_SKIP() << why;
    const long n_images = 7;
    std::vector<double> pos;
    std::vector<double> boxes;
    std::vector<int32_t> z;
    packHarmonicBand(pos, boxes, z, n_images);
    const double end0 = pos[0];
    const double end6 = pos[18];
    eon_relax_band_t band{};
    band.version = eon_relax_version_t EON_RELAX_VERSION_INIT;
    band.n_images = n_images;
    band.n_atoms = 1;
    band.positions = pos.data();
    band.atomic_nrs = z.data();
    band.boxes = boxes.data();
    HarmonicCtx ctx;
    gpr::neb::detail::DestEonNebEngine engine;
    ASSERT_TRUE(engine.bind(*client, band, harmonicSurface, &ctx));
    InteriorBand interiors(Eigen::Map<Eigen::VectorXd>(pos.data() + 3, 15));
    ASSERT_TRUE(engine.step(interiors, 0.2));
    EXPECT_EQ(engine.iteration(), 1);
    EXPECT_EQ(interiors.positions().size(), 15);
    EXPECT_DOUBLE_EQ(pos[0], end0);
    EXPECT_DOUBLE_EQ(pos[18], end6);
    EXPECT_GT(ctx.calls, 0);
    EXPECT_FALSE(ctx.image_ids.empty());
}

TEST(DestEonNebEngineTest, ResetReinitializesTheDestStepper)
{
    gpr::neb::EonRelaxClient* client = nullptr;
    std::string why;
    if (!tryLoadDest(client, why)) GTEST_SKIP() << why;
    client->reset();
    const long n_images = 7;
    std::vector<double> pos;
    std::vector<double> boxes;
    std::vector<int32_t> z;
    packHarmonicBand(pos, boxes, z, n_images);
    eon_relax_band_t band{};
    band.version = eon_relax_version_t EON_RELAX_VERSION_INIT;
    band.n_images = n_images;
    band.n_atoms = 1;
    band.positions = pos.data();
    band.atomic_nrs = z.data();
    band.boxes = boxes.data();
    HarmonicCtx ctx;
    gpr::neb::detail::DestEonNebEngine engine;
    ASSERT_TRUE(engine.bind(*client, band, harmonicSurface, &ctx));
    InteriorBand interiors(Eigen::Map<Eigen::VectorXd>(pos.data() + 3, 15));
    ASSERT_TRUE(engine.step(interiors, 0.2));
    const auto first_ids = ctx.image_ids;
    engine.reset();
    ctx.image_ids.clear();
    ASSERT_TRUE(engine.step(interiors, 0.2));
    EXPECT_EQ(engine.iteration(), 1);
    EXPECT_EQ(ctx.image_ids, first_ids);
}

TEST(DestEonNebEngineTest, ClientStepRefusesAChangedSurface)
{
    gpr::neb::EonRelaxClient* client = nullptr;
    std::string why;
    if (!tryLoadDest(client, why)) GTEST_SKIP() << why;
    client->reset();
    const long n_images = 7;
    std::vector<double> pos;
    std::vector<double> boxes;
    std::vector<int32_t> z;
    packHarmonicBand(pos, boxes, z, n_images);
    eon_relax_band_t band{};
    band.version = eon_relax_version_t EON_RELAX_VERSION_INIT;
    band.n_images = n_images;
    band.n_atoms = 1;
    band.positions = pos.data();
    band.atomic_nrs = z.data();
    band.boxes = boxes.data();
    HarmonicCtx ctx;
    eon_relax_outcome_t out{};
    ASSERT_EQ(client->step(band, harmonicSurface, &ctx, out), EON_RELAX_OK);
    auto other = [](void*, eon_relax_surface_request_t*) -> int { return 0; };
    EXPECT_EQ(client->step(band, other, &ctx, out),
              EON_RELAX_INVALID_PARAMETER);
}
