// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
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
    explicit InteriorBand(Eigen::VectorXd x) : x_(std::move(x)) { }

    [[nodiscard]] Eigen::VectorXd positions() const override
    {
        return x_;
    }
    [[nodiscard]] Eigen::VectorXd force() const override
    {
        return -x_;
    }
    void setPositions(const Eigen::VectorXd& positions) override
    {
        x_ = positions;
    }
    bool refresh(bool) override
    {
        return true;
    }
    [[nodiscard]] Eigen::Index imageDof() const override
    {
        return 3;
    }

private:
    Eigen::VectorXd x_;
};

class FailRefreshBand : public InteriorBand {
public:
    using InteriorBand::InteriorBand;
    bool refresh(bool) override
    {
        return false;
    }
};

struct HarmonicCtx {
    long calls = 0;
    std::vector<int64_t> image_ids;
};

int twoAtomPerpWellSurface(void* user, eon_relax_surface_request_t* req)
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
        for (long k = 0; k < 3 * n_atoms; ++k)
            f[k] = 0.0;
        const double x0 = p[0];
        const double y0 = p[1] - 1.0;
        const double x1 = n_atoms > 1 ? p[3] : 0.0;
        const double y1 = n_atoms > 1 ? p[4] : 0.0;
        const double xs0 = x0 * x0 - 1.0;
        const double xs1 = x1 * x1 - 1.0;
        req->energies[s] =
            0.5 * xs0 * xs0 + 0.5 * xs1 * xs1 + 0.5 * (y0 * y0 + y1 * y1);
        f[0] = -2.0 * x0 * xs0;
        f[1] = -y0;
        if (n_atoms > 1) {
            f[3] = -2.0 * x1 * xs1;
            f[4] = -y1;
        }
        if (req->variances != nullptr) req->variances[s] = 0.0;
    }
    return 0;
}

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

void packTwoAtomSaddle(std::vector<double>& pos, std::vector<double>& boxes,
                       std::vector<int32_t>& z, long n_images)
{
    const long n_atoms = 2;
    pos.assign(static_cast<std::size_t>(n_images * 3 * n_atoms), 0.0);
    boxes.assign(static_cast<std::size_t>(n_images * 9), 0.0);
    z.assign(2, 1);
    for (long im = 0; im < n_images; ++im) {
        const double t =
            static_cast<double>(im) / static_cast<double>(n_images - 1);
        const double x = 2.0 - 4.0 * t;
        pos[static_cast<std::size_t>(im * 6)] = x;
        pos[static_cast<std::size_t>(im * 6 + 3)] = x;
        double* b = boxes.data() + im * 9;
        b[0] = b[4] = b[8] = 10.0;
    }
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

TEST(DestEonNebEngineTest, ProductionGpnebIsDestLbfgsForbidsDestEon)
{
    // Dest eOn NEB stays opt-in. dest L-BFGS is the USE_RGMIN
    // production default; InternalLbfgs remains the parity harness.
    std::ifstream in("gpr/neb/GPNEB.cpp");
    ASSERT_TRUE(in.good()) << "cannot read gpr/neb/GPNEB.cpp from meson "
                              "project_source_root workdir";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("DestLbfgsEngine dest_lbfgs_engine"), std::string::npos);
    EXPECT_NE(src.find("InternalLbfgsEngine band_optimizer"),
              std::string::npos);
    EXPECT_EQ(src.find("DestEonNebEngine"), std::string::npos);
}

TEST(DestEonNebEngineTest, AppliesTrialThroughStepPositions)
{
    std::ifstream in("gpr/neb/DestEonNebEngine.h");
    ASSERT_TRUE(in.good()) << "cannot read gpr/neb/DestEonNebEngine.h from "
                              "meson project_source_root workdir";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("objective.stepPositions(before"), std::string::npos)
        << "dest eOn trial x must go through host stepPositions";
    EXPECT_EQ(src.find("setPositions(after)"), std::string::npos)
        << "dest eOn must not plant raw dest trial x";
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
    client->reset();
    const long n_images = 7;
    std::vector<double> pos;
    std::vector<double> boxes;
    std::vector<int32_t> z;
    packTwoAtomSaddle(pos, boxes, z, n_images);
    const double end0 = pos[0];
    const double end6 = pos[36];
    const double y0 = pos[7];
    eon_relax_band_t band{};
    band.version = eon_relax_version_t EON_RELAX_VERSION_INIT;
    band.n_images = n_images;
    band.n_atoms = 2;
    band.positions = pos.data();
    band.atomic_nrs = z.data();
    band.boxes = boxes.data();
    HarmonicCtx ctx;
    gpr::neb::detail::DestEonNebEngine engine;
    ASSERT_TRUE(engine.bind(*client, band, twoAtomPerpWellSurface, &ctx));
    InteriorBand interiors(Eigen::Map<Eigen::VectorXd>(pos.data() + 6, 30));
    ASSERT_TRUE(engine.step(interiors, 0.2));
    EXPECT_EQ(engine.iteration(), 1);
    EXPECT_EQ(interiors.positions().size(), 30);
    EXPECT_DOUBLE_EQ(pos[0], end0);
    EXPECT_DOUBLE_EQ(pos[36], end6);
    EXPECT_GT(std::abs(pos[7] - y0), 1e-6);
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

struct AcquireRec {
    int arm = 0;
    int image = -1;
    bool operator==(const AcquireRec& o) const
    {
        return arm == o.arm && image == o.image;
    }
};

void applyTwoAtomPerpWell(gpr::neb::NEBPath& path)
{
    for (int i = 0; i < path.numImages(); ++i) {
        const Eigen::VectorXd& x = path.image(i).positions;
        Eigen::VectorXd g = Eigen::VectorXd::Zero(x.size());
        const double x0 = x(0);
        const double y0 = x(1) - 1.0;
        const double x1 = x.size() > 3 ? x(3) : 0.0;
        const double y1 = x.size() > 4 ? x(4) : 0.0;
        const double xs0 = x0 * x0 - 1.0;
        const double xs1 = x1 * x1 - 1.0;
        g(0) = 2.0 * x0 * xs0;
        g(1) = y0;
        if (x.size() > 3) g(3) = 2.0 * x1 * xs1;
        if (x.size() > 4) g(4) = y1;
        path.image(i).energy =
            0.5 * xs0 * xs0 + 0.5 * xs1 * xs1 + 0.5 * (y0 * y0 + y1 * y1);
        path.image(i).gradient = g;
        path.image(i).evaluated = true;
    }
    path.computeNEBForces();
}

AcquireRec recordAcquire(const gpr::neb::NEBPath& path)
{
    const int n = path.numImages();
    const int hi = path.highestEnergyImageIndex();
    std::vector<char> evaluated(static_cast<std::size_t>(n), 0);
    std::vector<char> observed(static_cast<std::size_t>(n), 0);
    std::vector<char> certified(static_cast<std::size_t>(n), 0);
    std::vector<double> var(static_cast<std::size_t>(n), 0.0);
    evaluated[0] = observed[0] = 1;
    evaluated[static_cast<std::size_t>(n - 1)] =
        observed[static_cast<std::size_t>(n - 1)] = 1;
    for (int i = 0; i < n; ++i)
        var[static_cast<std::size_t>(i)] = path.image(i).energy;
    const gpr::neb::detail::OieOracleTargetPlanner planner(
        n, false, true, hi, evaluated, observed, certified, var);
    const gpr::neb::detail::ProposalAcquisitionTarget rejected;
    const auto d = planner.selectPriorityTarget(rejected, true, hi, hi);
    return {static_cast<int>(d.arm), d.image_index};
}

void copyBandIntoPath(gpr::neb::NEBPath& path, const std::vector<double>& pos,
                      long n_images)
{
    const Eigen::Index stride = path.image(0).positions.size();
    for (long i = 0; i < n_images; ++i) {
        path.image(static_cast<int>(i)).positions =
            Eigen::Map<const Eigen::VectorXd>(pos.data() + i * stride, stride);
    }
}

TEST(DestEonNebEngineTest, AcquireSequenceMatchesInternalLbfgs)
{
    gpr::neb::EonRelaxClient* client = nullptr;
    std::string why;
    if (!tryLoadDest(client, why)) GTEST_SKIP() << why;
    client->reset();

    Eigen::VectorXd init(6), fin(6);
    init << 2.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    fin << -2.0, 0.0, 0.0, -2.0, 0.0, 0.0;
    const int n_interiors = 5;
    const long n_images = n_interiors + 2;
    const long n_atoms = 2;
    const double spring = 5.0;

    gpr::neb::NEBPath host_path(init, fin, n_interiors, spring);
    auto host_refresh = [&host_path]() {
        applyTwoAtomPerpWell(host_path);
        return true;
    };
    ASSERT_TRUE(host_refresh());
    host_path.enableClimbingImage();
    gpr::neb::detail::NEBBandObjective host_obj(host_path, host_refresh);
    gpr::neb::detail::InternalLbfgsEngine host;
    std::vector<AcquireRec> host_seq;
    for (int k = 0; k < 3; ++k) {
        ASSERT_TRUE(host.step(host_obj, 0.2));
        ASSERT_TRUE(host_obj.refresh(false));
        host_seq.push_back(recordAcquire(host_path));
    }

    std::vector<double> pos(static_cast<std::size_t>(n_images * 3 * n_atoms),
                            0.0);
    std::vector<double> boxes(static_cast<std::size_t>(n_images * 9), 0.0);
    std::vector<int32_t> z = {1, 1};
    for (long im = 0; im < n_images; ++im) {
        const double t =
            static_cast<double>(im) / static_cast<double>(n_images - 1);
        const double x = init(0) + t * (fin(0) - init(0));
        pos[static_cast<std::size_t>(im * 6 + 0)] = x;
        pos[static_cast<std::size_t>(im * 6 + 3)] = x;
        double* b = boxes.data() + im * 9;
        b[0] = b[4] = b[8] = 10.0;
    }
    const std::vector<double> pos0 = pos;
    eon_relax_band_t band{};
    band.version = eon_relax_version_t EON_RELAX_VERSION_INIT;
    band.n_images = n_images;
    band.n_atoms = n_atoms;
    band.positions = pos.data();
    band.atomic_nrs = z.data();
    band.boxes = boxes.data();
    HarmonicCtx ctx;
    gpr::neb::detail::DestEonNebEngine dest;
    ASSERT_TRUE(dest.bind(*client, band, twoAtomPerpWellSurface, &ctx));
    InteriorBand interiors(Eigen::Map<Eigen::VectorXd>(
        pos.data() + 6, (n_images - 2) * 3 * n_atoms));
    gpr::neb::NEBPath dest_view(init, fin, n_interiors, spring);
    std::vector<AcquireRec> dest_seq;
    std::vector<std::string> band_e;
    for (int k = 0; k < 3; ++k) {
        ASSERT_TRUE(dest.step(interiors, 0.2));
        copyBandIntoPath(dest_view, pos, n_images);
        applyTwoAtomPerpWell(dest_view);
        dest_view.enableClimbingImage();
        dest_seq.push_back(recordAcquire(dest_view));
        std::string snap;
        for (int im = 0; im < dest_view.numImages(); ++im) {
            snap += " h" + std::to_string(im) + "=" +
                    std::to_string(host_path.image(im).energy);
            snap += " d" + std::to_string(im) + "=" +
                    std::to_string(dest_view.image(im).energy);
        }
        band_e.push_back(std::move(snap));
    }
    double moved = 0.0;
    for (std::size_t i = 6; i < pos.size() - 6; ++i)
        moved = std::max(moved, std::abs(pos[i] - pos0[i]));
    EXPECT_GT(moved, 1e-6) << "dest last_status=" << dest.lastStatus()
                           << " dest max_force=" << dest.lastMaxForce()
                           << " surface_calls=" << ctx.calls;
    ASSERT_EQ(host_seq.size(), dest_seq.size());
    for (std::size_t i = 0; i < host_seq.size(); ++i) {
        EXPECT_EQ(host_seq[i].arm, dest_seq[i].arm)
            << "step " << i << band_e[i];
        EXPECT_EQ(host_seq[i].image, dest_seq[i].image)
            << "step " << i << band_e[i];
    }
}

TEST(DestEonNebEngineTest, HostRetractsDestTrial)
{
    class Retract : public InteriorBand {
    public:
        explicit Retract(Eigen::VectorXd x)
            : InteriorBand(x), start_(std::move(x))
        {
        }
        mutable int step_calls = 0;
        mutable std::vector<Eigen::VectorXd> retracted;
        bool wrote_raw_dest_trial = false;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            Eigen::VectorXd out = positions + 0.5 * step;
            retracted.push_back(out);
            return out;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            bool from_step = false;
            for (const auto& r: retracted) {
                if (positions.isApprox(r, 1e-14)) {
                    from_step = true;
                    break;
                }
            }
            if (!from_step && !positions.isApprox(start_, 1e-14)) {
                wrote_raw_dest_trial = true;
            }
            InteriorBand::setPositions(positions);
        }

    private:
        Eigen::VectorXd start_;
    };

    gpr::neb::EonRelaxClient* client = nullptr;
    std::string why;
    if (!tryLoadDest(client, why)) GTEST_SKIP() << why;
    client->reset();
    const long n_images = 7;
    std::vector<double> pos;
    std::vector<double> boxes;
    std::vector<int32_t> z;
    packTwoAtomSaddle(pos, boxes, z, n_images);
    eon_relax_band_t band{};
    band.version = eon_relax_version_t EON_RELAX_VERSION_INIT;
    band.n_images = n_images;
    band.n_atoms = 2;
    band.positions = pos.data();
    band.atomic_nrs = z.data();
    band.boxes = boxes.data();
    HarmonicCtx ctx;
    gpr::neb::detail::DestEonNebEngine engine;
    ASSERT_TRUE(engine.bind(*client, band, twoAtomPerpWellSurface, &ctx));
    Retract interiors(Eigen::Map<Eigen::VectorXd>(pos.data() + 6, 30));
    ASSERT_TRUE(engine.step(interiors, 0.2));
    EXPECT_FALSE(interiors.wrote_raw_dest_trial)
        << "dest eOn planted unretracted dest trial x";
    EXPECT_GE(interiors.step_calls, 1);
}

TEST(DestEonNebEngineTest, FailedRefreshRestoresPreStepInteriors)
{
    gpr::neb::EonRelaxClient* client = nullptr;
    std::string why;
    if (!tryLoadDest(client, why)) GTEST_SKIP() << why;
    client->reset();
    const long n_images = 7;
    std::vector<double> pos;
    std::vector<double> boxes;
    std::vector<int32_t> z;
    packTwoAtomSaddle(pos, boxes, z, n_images);
    eon_relax_band_t band{};
    band.version = eon_relax_version_t EON_RELAX_VERSION_INIT;
    band.n_images = n_images;
    band.n_atoms = 2;
    band.positions = pos.data();
    band.atomic_nrs = z.data();
    band.boxes = boxes.data();
    HarmonicCtx ctx;
    gpr::neb::detail::DestEonNebEngine engine;
    ASSERT_TRUE(engine.bind(*client, band, twoAtomPerpWellSurface, &ctx));
    FailRefreshBand interiors(Eigen::Map<Eigen::VectorXd>(pos.data() + 6, 30));
    const Eigen::VectorXd before = interiors.positions();
    const std::vector<double> band_before = pos;
    EXPECT_FALSE(engine.step(interiors, 0.2));
    EXPECT_EQ(engine.iteration(), 0);
    ASSERT_EQ(interiors.positions().size(), before.size());
    EXPECT_TRUE(interiors.positions().isApprox(before));
    for (std::size_t i = 0; i < pos.size(); ++i)
        EXPECT_DOUBLE_EQ(pos[i], band_before[i]);
}

TEST(DestEonNebEngineTest, StepAppliesHostAtomMaxmove)
{
    gpr::neb::EonRelaxClient* client = nullptr;
    std::string why;
    if (!tryLoadDest(client, why)) GTEST_SKIP() << why;
    client->reset();
    const long n_images = 7;
    std::vector<double> pos;
    std::vector<double> boxes;
    std::vector<int32_t> z;
    packTwoAtomSaddle(pos, boxes, z, n_images);
    eon_relax_band_t band{};
    band.version = eon_relax_version_t EON_RELAX_VERSION_INIT;
    band.n_images = n_images;
    band.n_atoms = 2;
    band.positions = pos.data();
    band.atomic_nrs = z.data();
    band.boxes = boxes.data();
    HarmonicCtx ctx;
    gpr::neb::detail::DestEonNebEngine engine;
    ASSERT_TRUE(engine.bind(*client, band, twoAtomPerpWellSurface, &ctx));
    InteriorBand interiors(Eigen::Map<Eigen::VectorXd>(pos.data() + 6, 30));
    const Eigen::VectorXd before = interiors.positions();
    const double max_move = 0.01;
    ASSERT_TRUE(engine.step(interiors, max_move));
    const Eigen::VectorXd after = interiors.positions();
    ASSERT_EQ(after.size(), before.size());
    for (Eigen::Index a = 0; a < after.size() / 3; ++a) {
        const double n =
            (after.segment<3>(3 * a) - before.segment<3>(3 * a)).norm();
        EXPECT_LE(n, max_move + 1e-12) << "atom " << a;
    }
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
