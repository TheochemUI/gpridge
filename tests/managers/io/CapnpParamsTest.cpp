#include "CapnpParamsTest.h"

#include <capnp/any.h>
#include <capnp/message.h>
#include <capnp/serialize.h>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "../../../structures/Structures.h"
#include "managers/io/CapnProtoManager.h"
#include "managers/io/FileManager.h"
#include "managers/io/UnifiedConfigMessage.h"
#include "schema/gprd_params.capnp.h"

namespace gpr {
namespace tests {

namespace {

#ifdef __linux__
// Move-only owner. MappedFixture's constructor throws after open(), and a
// raw descriptor would leak because the fixture destructor does not run.
class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) noexcept : fd_(fd) { }
    ~UniqueFd()
    {
        reset();
    }

    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;

    UniqueFd(UniqueFd&& other) noexcept : fd_(other.release()) { }
    UniqueFd& operator=(UniqueFd&& other) noexcept
    {
        if (this != &other) reset(other.release());
        return *this;
    }

    [[nodiscard]] int get() const noexcept
    {
        return fd_;
    }

    void reset(int fd = -1) noexcept
    {
        if (fd_ >= 0) close(fd_);
        fd_ = fd;
    }

    [[nodiscard]] int release() noexcept
    {
        const int fd = fd_;
        fd_ = -1;
        return fd;
    }

private:
    int fd_ = -1;
};

class MappedFixture {
public:
    explicit MappedFixture(const std::string& path)
    {
        fd_ = UniqueFd(open(path.c_str(), O_RDONLY | O_CLOEXEC));
        if (fd_.get() < 0)
            throw std::runtime_error("Could not open fixture: " + path);

        struct stat file_stats { };
        if (fstat(fd_.get(), &file_stats) < 0) {
            throw std::runtime_error("Could not stat fixture: " + path);
        }

        if (file_stats.st_size <= 0 ||
            file_stats.st_size % static_cast<off_t>(sizeof(capnp::word)) != 0) {
            throw std::runtime_error(
                "Fixture must contain complete Cap'n Proto words: " + path);
        }

        size_ = static_cast<std::size_t>(file_stats.st_size);
        mapped_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_.get(), 0);
        if (mapped_ == MAP_FAILED) {
            mapped_ = nullptr;
            throw std::runtime_error("Could not map fixture: " + path);
        }
    }

    ~MappedFixture()
    {
        if (mapped_ != nullptr) munmap(mapped_, size_);
    }

    MappedFixture(const MappedFixture&) = delete;
    MappedFixture& operator=(const MappedFixture&) = delete;

    [[nodiscard]] kj::ArrayPtr<const capnp::word> words() const
    {
        return kj::ArrayPtr<const capnp::word>(
            static_cast<const capnp::word*>(mapped_),
            size_ / sizeof(capnp::word));
    }

private:
    UniqueFd fd_;
    void* mapped_ = nullptr;
    std::size_t size_ = 0;
};
#endif

template <typename Bounded>
std::size_t pointerSlots(Bounded bounded)
{
    return static_cast<std::size_t>(capnp::unbound(bounded));
}

std::vector<capnp::word> readFixtureWords(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Could not open fixture: " + path);
    }
    in.seekg(0, std::ios::end);
    const auto size = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (size == 0 || size % sizeof(capnp::word) != 0) {
        throw std::runtime_error(
            "Fixture must contain complete Cap'n Proto words: " + path);
    }

    std::vector<capnp::word> words(size / sizeof(capnp::word));
    in.read(reinterpret_cast<char*>(words.data()),
            static_cast<std::streamsize>(size));
    if (!in.good() && !in.eof()) {
        throw std::runtime_error("Could not read fixture: " + path);
    }
    return words;
}

}  // namespace
CapnpParamsTest::CapnpParamsTest() { }

CapnpParamsTest::~CapnpParamsTest() { }

TEST(ParameterLoading, LegacyVsCapnp)
{
    // --- Phase 1: Load parameters using the legacy FileManager ---
    gpr::InputParameters params_legacy;
    gpr::io::FileManager fm;
    ASSERT_NO_THROW({ fm.readInputFile("input/input.dat", params_legacy); })
        << "Test prerequisite failed: could not parse legacy input.dat";

    // --- Phase 2: Load parameters using the new Cap'n Proto loader ---
    gpr::InputParameters params_capnp;
    ASSERT_NO_THROW({
        gpr::io::loadParametersFromCapnp("input/capnp_params.bin",
                                         params_capnp);
    }) << "The new Cap'n Proto loader threw an exception.";

    // --- Phase 3: Assert that the two structures are identical ---

    // Integers & Bools
    EXPECT_EQ(params_legacy.i_dist.value, params_capnp.i_dist.value);
    EXPECT_EQ(params_legacy.i_run.value, params_capnp.i_run.value);
    EXPECT_EQ(params_legacy.actdist_fro.value, params_capnp.actdist_fro.value);
    EXPECT_EQ(params_legacy.num_iter_initrot.value,
              params_capnp.num_iter_initrot.value);
    EXPECT_EQ(params_legacy.num_iter_rot_gp.value,
              params_capnp.num_iter_rot_gp.value);
    EXPECT_EQ(params_legacy.num_bigiter.value, params_capnp.num_bigiter.value);
    EXPECT_EQ(params_legacy.num_iter.value, params_capnp.num_iter.value);
    EXPECT_EQ(params_legacy.num_bigiter_initloc.value,
              params_capnp.num_bigiter_initloc.value);
    EXPECT_EQ(params_legacy.num_bigiter_initparam.value,
              params_capnp.num_bigiter_initparam.value);
    EXPECT_EQ(params_legacy.islarge_num_iter.value,
              params_capnp.islarge_num_iter.value);
    EXPECT_EQ(params_legacy.max_iter.value, params_capnp.max_iter.value);
    EXPECT_EQ(params_legacy.start_prune_at.value,
              params_capnp.start_prune_at.value);
    EXPECT_EQ(params_legacy.nprune_vals.value, params_capnp.nprune_vals.value);
    EXPECT_EQ(params_legacy.divisor_T_dimer_gp.value,
              params_capnp.divisor_T_dimer_gp.value);
    EXPECT_EQ(params_legacy.report_level.value,
              params_capnp.report_level.value);
    EXPECT_EQ(params_legacy.debug_level.value, params_capnp.debug_level.value);
    EXPECT_EQ(static_cast<bool>(params_legacy.initrot_nogp.value),
              static_cast<bool>(params_capnp.initrot_nogp.value));
    EXPECT_EQ(params_legacy.use_prune.value, params_capnp.use_prune.value);
    EXPECT_EQ(params_legacy.es_use_adaptive_threshold.value,
              params_capnp.es_use_adaptive_threshold.value);
    EXPECT_EQ(params_legacy.es_half_life.value,
              params_capnp.es_half_life.value);
    EXPECT_EQ(params_legacy.use_alpha_k_predict_mean.value,
              params_capnp.use_alpha_k_predict_mean.value);
    EXPECT_EQ(params_legacy.use_alpha_k_laplace_mean.value,
              params_capnp.use_alpha_k_laplace_mean.value);
    EXPECT_EQ(params_legacy.use_training_geometry_handle.value,
              params_capnp.use_training_geometry_handle.value);
    EXPECT_EQ(params_legacy.profile_predict_mean.value,
              params_capnp.profile_predict_mean.value);
    EXPECT_EQ(params_legacy.profile_energy_split.value,
              params_capnp.profile_energy_split.value);
    EXPECT_EQ(params_legacy.profile_gradient_split.value,
              params_capnp.profile_gradient_split.value);
    EXPECT_EQ(params_legacy.profile_dimer_times.value,
              params_capnp.profile_dimer_times.value);
    EXPECT_EQ(params_legacy.log_training_geometry.value,
              params_capnp.log_training_geometry.value);
    EXPECT_EQ(params_legacy.log_rank_block_cholesky.value,
              params_capnp.log_rank_block_cholesky.value);
    EXPECT_EQ(params_legacy.scalapack_block_size.value,
              params_capnp.scalapack_block_size.value);
    EXPECT_EQ(params_legacy.scalapack_nprow.value,
              params_capnp.scalapack_nprow.value);

    // Doubles
    EXPECT_DOUBLE_EQ(params_legacy.dimer_sep.value,
                     params_capnp.dimer_sep.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_dimer.value, params_capnp.T_dimer.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_anglerot_init.value,
                     params_capnp.T_anglerot_init.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_anglerot_gp.value,
                     params_capnp.T_anglerot_gp.value);
    EXPECT_DOUBLE_EQ(params_legacy.disp_max.value, params_capnp.disp_max.value);
    EXPECT_DOUBLE_EQ(params_legacy.ratio_at_limit.value,
                     params_capnp.ratio_at_limit.value);
    EXPECT_DOUBLE_EQ(params_legacy.gp_sigma2.value,
                     params_capnp.gp_sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.jitter_sigma2.value,
                     params_capnp.jitter_sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.sigma2.value, params_capnp.sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_mu.value, params_capnp.prior_mu.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_nu.value, params_capnp.prior_nu.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_s2.value, params_capnp.prior_s2.value);
    EXPECT_DOUBLE_EQ(params_legacy.laplace_skip_scg_threshold.value,
                     params_capnp.laplace_skip_scg_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.lambda.value, params_capnp.lambda.value);
    EXPECT_DOUBLE_EQ(params_legacy.lambda_limit.value,
                     params_capnp.lambda_limit.value);
    EXPECT_DOUBLE_EQ(params_legacy.tolerance_func.value,
                     params_capnp.tolerance_func.value);
    EXPECT_DOUBLE_EQ(params_legacy.tolerance_sol.value,
                     params_capnp.tolerance_sol.value);
    EXPECT_DOUBLE_EQ(params_legacy.prune_threshold.value,
                     params_capnp.prune_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.rotation_removal_projection_threshold.value,
                     params_capnp.rotation_removal_projection_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_threshold.value,
                     params_capnp.es_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_adaptive_A.value,
                     params_capnp.es_adaptive_A.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_adaptive_floor.value,
                     params_capnp.es_adaptive_floor.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_t_min.value, params_capnp.es_t_min.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_delta_explore.value,
                     params_capnp.es_delta_explore.value);

    // Strings
    EXPECT_STREQ(params_legacy.method_rot.value.c_str(),
                 params_capnp.method_rot.value.c_str());
    EXPECT_STREQ(params_legacy.method_trans.value.c_str(),
                 params_capnp.method_trans.value.c_str());
    EXPECT_STREQ(params_legacy.optimization_alg.value.c_str(),
                 params_capnp.optimization_alg.value.c_str());
    EXPECT_STREQ(params_legacy.check_derivative.value.c_str(),
                 params_capnp.check_derivative.value.c_str());
    EXPECT_STREQ(params_legacy.curvature_mode.value.c_str(),
                 params_capnp.curvature_mode.value.c_str());
    EXPECT_STREQ(params_legacy.debug_output_dir.value.c_str(),
                 params_capnp.debug_output_dir.value.c_str());
    EXPECT_STREQ(params_legacy.cutlass_plugin_path.value.c_str(),
                 params_capnp.cutlass_plugin_path.value.c_str());

    // Arrays
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.dist_sp.value[i],
                         params_capnp.dist_sp.value[i]);
    }
    for (int i = 0; i < 2; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.param_trans.value[i],
                         params_capnp.param_trans.value[i]);
    }
    for (int i = 0; i < 9; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.cell_dimensions.value[i],
                         params_capnp.cell_dimensions.value[i]);
    }

    gpr::io::UnifiedConfigMessage shipped("input/capnp_params.bin");
    gpr::InputParameters through_unified;
    gpr::io::applyDimerConfigFromCapnp(shipped.reader(), through_unified);
    EXPECT_DOUBLE_EQ(through_unified.actdist_fro.value,
                     params_capnp.actdist_fro.value);
    EXPECT_DOUBLE_EQ(through_unified.T_dimer.value, params_capnp.T_dimer.value);
    EXPECT_EQ(through_unified.i_dist.value, params_capnp.i_dist.value);
}

TEST(ParameterLoading, LegacySchemaRoundTripsThroughTheUnifiedReader)
{
    capnp::MallocMessageBuilder message;
    auto legacy = message.initRoot<::InputParameters>();
    legacy.getProblem().setActdistFro(4.25);
    legacy.getProblem().setFinalConvergenceForce(0.017);
    legacy.getRunSelector().setIDist(2);
    legacy.getGpr().setGpSigma2(2.5e-4);
    const auto bytes = capnp::messageToFlatArray(message);
    const auto path =
        std::filesystem::temp_directory_path() / "legacy-gprd.capnp.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto raw = bytes.asBytes();
        out.write(reinterpret_cast<const char*>(raw.begin()),
                  static_cast<std::streamsize>(raw.size()));
    }

    gpr::InputParameters direct;
    gpr::io::loadParametersFromCapnp(path.string(), direct);
    gpr::io::UnifiedConfigMessage unified(path.string());
    gpr::InputParameters via;
    gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
    EXPECT_DOUBLE_EQ(via.actdist_fro.value, direct.actdist_fro.value);
    EXPECT_DOUBLE_EQ(via.actdist_fro.value, 4.25);
    EXPECT_DOUBLE_EQ(via.T_dimer.value, 0.017);
    EXPECT_EQ(via.i_dist.value, 2);
    EXPECT_DOUBLE_EQ(via.gp_sigma2.value, 2.5e-4);
    std::filesystem::remove(path);
}

TEST(ParameterLoading, CurrentSchemaIsNotReadAsLegacy)
{
    capnp::MallocMessageBuilder message;
    auto written = message.initRoot<gpr::schema::InputParameters>();
    written.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
    written.getMethod().initDimer().setActdistFro(9.5);
    written.getGpr().setGpSigma2(7.5e-4);
    const auto bytes = capnp::messageToFlatArray(message);
    const auto path =
        std::filesystem::temp_directory_path() / "unified-params.capnp.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto raw = bytes.asBytes();
        out.write(reinterpret_cast<const char*>(raw.begin()),
                  static_cast<std::streamsize>(raw.size()));
    }
    gpr::io::UnifiedConfigMessage unified(path.string());
    gpr::InputParameters via;
    gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
    EXPECT_DOUBLE_EQ(via.actdist_fro.value, 9.5);
    EXPECT_DOUBLE_EQ(via.gp_sigma2.value, 7.5e-4);
    std::filesystem::remove(path);
}

TEST(ParameterLoading, MappedFixtureClosesDescriptorWhenConstructorThrows)
{
    const auto path = std::filesystem::temp_directory_path() /
                      "gpridge-zero-length-capnp-fixture.bin";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
    }
    ASSERT_EQ(std::filesystem::file_size(path), std::uintmax_t{0});

    const int next_descriptor = dup(STDERR_FILENO);
    ASSERT_GE(next_descriptor, 0);
    ASSERT_EQ(close(next_descriptor), 0);

    EXPECT_THROW({ MappedFixture fixture(path.string()); }, std::runtime_error);

    errno = 0;
    EXPECT_EQ(fcntl(next_descriptor, F_GETFD), -1);
    EXPECT_EQ(errno, EBADF);
    std::filesystem::remove(path);
}
#endif

TEST(ParameterLoading, HistoricalUnifiedBinaryKeepsItsUnifiedLayout)
{
    // Generated from schema/params.capnp at
    // 78b19b38305d4469994702ef7e5ba276a79128e1, before later top-level
    // schema additions. This is a serialized historical unified message, not a
    // hand-crafted root shape.
    const auto fixture_path = "tests/data/older-unified-params.bin";
    const auto fixture_words = readFixtureWords(fixture_path);
    capnp::FlatArrayMessageReader reader(kj::ArrayPtr<const capnp::word>(
        fixture_words.data(), fixture_words.size()));
    const auto any =
        reader.getRoot<capnp::AnyPointer>().getAs<capnp::AnyStruct>();
    const std::size_t fixture_root_pointers = any.getPointerSection().size();
    const std::size_t legacy_root_pointers =
        pointerSlots(capnp::_::structSize<::InputParameters>().pointers);
    const std::size_t current_root_pointers = pointerSlots(
        capnp::_::structSize<gpr::schema::InputParameters>().pointers);
    EXPECT_EQ(legacy_root_pointers, 15u);
    EXPECT_EQ(fixture_root_pointers, 22u);
    EXPECT_EQ(current_root_pointers, 23u);
    EXPECT_FALSE(gpr::io::readerIsLegacyDimer(reader));

    gpr::io::UnifiedConfigMessage unified(fixture_path);
    EXPECT_EQ(unified.reader().getRunSelector().getIDist(), 17);
    EXPECT_EQ(unified.reader().getSchemaVersion(), 1);
}
} /* namespace tests */
} /* namespace gpr */
