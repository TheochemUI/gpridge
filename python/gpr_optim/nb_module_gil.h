// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// Keep the extension from declaring itself safe without the GIL.
//
// nanobind adds {Py_mod_gil, Py_MOD_GIL_NOT_USED} to the module slots when
// it is compiled with NB_FREE_THREADED (meson does that for a free-threaded
// interpreter). That declaration is a promise that the module needs no GIL.
// gpr_optim does not keep it: the GP model, the dimer and the NEB drivers
// hold unsynchronised mutable state, and the Python wrappers share process
// globals such as the linalg mode and the training product. Without the
// declaration a free-threaded interpreter re-enables the GIL when it imports
// the module, which is the safe behaviour.
//
// Include this header after <nanobind/nanobind.h> and before NB_MODULE. If a
// future change adds real synchronisation and a free-threaded test, delete
// this header and the include with it.
#pragma once

#ifdef NB_MODULE_SLOTS_2
#undef NB_MODULE_SLOTS_2
#endif
#define NB_MODULE_SLOTS_2 NB_MODULE_SLOTS_1
