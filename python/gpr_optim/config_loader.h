// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

// The configuration loaders of gprn and gprd, behind an interface that
// needs no Cap'n Proto header. The generated schema headers declare enum
// members that collide with macros of Python.h, so the module that holds
// the Python bindings cannot include them. This header only declares; the
// definitions are in config_loader.cpp, which is built when use_capnp is on.

#include <map>
#include <string>

#include "gpr/neb/GPNEB.h"
#include "gpr/neb/OCINEBController.h"
#include "structures/Structures.h"

namespace gpr::pyconfig {

/// Driver settings of a band configuration that the engine configurations
/// do not carry.
struct DriverSettings {
  std::string reactant;
  std::string product;
  std::string potential;
  std::string output;
  std::string con_output;
  int n_images = 8;
  unsigned int seed = 42;
  bool endpoint_assign = true;
};

struct NebFileConfig {
  gpr::neb::GPNEBConfig gpneb;
  gpr::neb::OCINEBConfig ocineb;
  DriverSettings driver;
  /// GP initialisation values the file sets explicitly.
  std::map<std::string, double> gp_init;
  std::string model_profile;
};

struct DimerFileConfig {
  gpr::InputParameters parameters;
  std::string model_profile;
};

/// Read a TOML or Cap'n Proto file as gprn does.
/// @throws std::exception with the loader message when the file is invalid.
NebFileConfig loadNebFileConfig(const std::string &path);

/// Read a TOML or Cap'n Proto file as gprd does.
DimerFileConfig loadDimerFileConfig(const std::string &path);

} // namespace gpr::pyconfig
