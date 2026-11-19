// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// libFuzzer driver for the seed-kernel text records.
//
// readSeedKernel and readSeedKernelAtomTypes take the archive a previous
// run wrote. Random and mutated text must be rejected, or applied, without
// a crash. The destination is a two-atom GP with one pair type.

#include <cstddef>
#include <cstdint>
#include <new>
#include <sstream>
#include <string>

#include "gpr/ml/GaussianProcessRegression.h"
#include "managers/io/SeedKernel.h"

namespace {

gpr::AtomsConfiguration twoAtoms()
{
    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 6);
    atoms.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    atoms.atomicNrs = gpr::FieldMatrixi::Ones(1, 2);
    atoms.type = gpr::FieldMatrixIdx::Zero(1, 2);
    atoms.is_frozen = gpr::FieldMatrixU8::Zero(1, 2);
    atoms.atoms_mov.positions = atoms.positions;
    atoms.atoms_mov.type = atoms.type;
    atoms.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    atoms.n_pt = 1;
    atoms.pair_cutoff = 0.0;
    atoms.pair_cutoff_width = 0.0;
    return atoms;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
    constexpr std::size_t kMaxBytes = 1 << 16;
    if (size > kMaxBytes) size = kMaxBytes;
    try {
        auto atoms = twoAtoms();
        gpr::InputParameters parameters;
        parameters.magnSigma2.value = 1.0;
        parameters.constSigma2.value = 0.0;
        parameters.sigma2.value = 1e-4;
        parameters.gp_sigma2.value = 1e-4;
        parameters.jitter_sigma2.value = 1e-5;
        gpr::GaussianProcessRegression model;
        model.initialize(parameters, atoms);
        model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(
            1.0);
        const std::string text(reinterpret_cast<const char*>(data), size);
        std::istringstream types(text);
        (void)gpr::io::readSeedKernelAtomTypes(types, atoms, parameters);
        std::istringstream kernel(text);
        (void)gpr::io::readSeedKernel(kernel, model, atoms, true);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (...) {
    }
    return 0;
}
