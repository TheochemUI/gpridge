// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "config_loader.h"

#include "managers/io/CapnProtoManager.h"
#include "managers/io/UnifiedConfigMessage.h"

namespace gpr::pyconfig {

NebFileConfig loadNebFileConfig(const std::string &path) {
  gpr::io::UnifiedConfigMessage message(
      path, gpr::io::UnifiedConfigMethod::AsWritten);
  const auto reader = message.reader();
  NebFileConfig out;
  gpr::io::applyNebConfigFromCapnp(reader, out.gpneb);
  gpr::io::applyOciConfigFromCapnp(reader, out.ocineb);
  gpr::io::NebDriverConfig driver;
  gpr::io::applyDriverConfigFromCapnp(reader, driver);
  out.driver.reactant = driver.reactant;
  out.driver.product = driver.product;
  out.driver.potential = driver.potential;
  out.driver.output = driver.output;
  out.driver.con_output = driver.con_output;
  out.driver.n_images = driver.n_images;
  out.driver.seed = driver.seed;
  out.driver.endpoint_assign = driver.endpoint_assign;
  const auto overrides = gpr::io::readGpInitializationOverrides(reader);
  if (overrides.gp_sigma2)
    out.gp_init["gp_sigma2"] = *overrides.gp_sigma2;
  if (overrides.jitter_sigma2)
    out.gp_init["jitter_sigma2"] = *overrides.jitter_sigma2;
  if (overrides.sigma2)
    out.gp_init["sigma2"] = *overrides.sigma2;
  if (overrides.max_iter)
    out.gp_init["max_iter"] = *overrides.max_iter;
  if (overrides.tolerance_func)
    out.gp_init["tolerance_func"] = *overrides.tolerance_func;
  if (overrides.tolerance_sol)
    out.gp_init["tolerance_sol"] = *overrides.tolerance_sol;
  out.model_profile = gpr::io::readGpModelProfile(reader);
  return out;
}

DimerFileConfig loadDimerFileConfig(const std::string &path) {
  gpr::io::UnifiedConfigMessage message(path,
                                        gpr::io::UnifiedConfigMethod::Dimer);
  const auto reader = message.reader();
  DimerFileConfig out;
  gpr::io::applyDimerConfigFromCapnp(reader, out.parameters);
  out.model_profile = gpr::io::readGpModelProfile(reader);
  return out;
}

} // namespace gpr::pyconfig
