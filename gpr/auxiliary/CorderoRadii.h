// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <array>

namespace gpr::geometry {

/// Cordero 2008 covalent radii (single-bond), indexed by atomic number
/// Z = 1..96. Units: picometres. Z = 0 sentinel reserved for the
/// "unknown / dummy" entry the lookup uses when Z is out of range.
inline constexpr std::array<double, 97> kCorderoRadiusPm = {
    /* 0  X  */ 0.0,
    /* 1  H  */ 31.0,
    /* 2  He */ 28.0,
    /* 3  Li */ 128.0,
    /* 4  Be */ 96.0,
    /* 5  B  */ 84.0,
    /* 6  C  */ 76.0,
    /* 7  N  */ 71.0,
    /* 8  O  */ 66.0,
    /* 9  F  */ 57.0,
    /* 10 Ne */ 58.0,
    /* 11 Na */ 166.0,
    /* 12 Mg */ 141.0,
    /* 13 Al */ 121.0,
    /* 14 Si */ 111.0,
    /* 15 P  */ 107.0,
    /* 16 S  */ 105.0,
    /* 17 Cl */ 102.0,
    /* 18 Ar */ 106.0,
    /* 19 K  */ 203.0,
    /* 20 Ca */ 176.0,
    /* 21 Sc */ 170.0,
    /* 22 Ti */ 160.0,
    /* 23 V  */ 153.0,
    /* 24 Cr */ 139.0,
    /* 25 Mn */ 139.0,
    /* 26 Fe */ 132.0,
    /* 27 Co */ 126.0,
    /* 28 Ni */ 124.0,
    /* 29 Cu */ 132.0,
    /* 30 Zn */ 122.0,
    /* 31 Ga */ 122.0,
    /* 32 Ge */ 120.0,
    /* 33 As */ 119.0,
    /* 34 Se */ 120.0,
    /* 35 Br */ 120.0,
    /* 36 Kr */ 116.0,
    /* 37 Rb */ 220.0,
    /* 38 Sr */ 195.0,
    /* 39 Y  */ 190.0,
    /* 40 Zr */ 175.0,
    /* 41 Nb */ 164.0,
    /* 42 Mo */ 154.0,
    /* 43 Tc */ 147.0,
    /* 44 Ru */ 146.0,
    /* 45 Rh */ 142.0,
    /* 46 Pd */ 139.0,
    /* 47 Ag */ 145.0,
    /* 48 Cd */ 144.0,
    /* 49 In */ 142.0,
    /* 50 Sn */ 139.0,
    /* 51 Sb */ 139.0,
    /* 52 Te */ 138.0,
    /* 53 I  */ 139.0,
    /* 54 Xe */ 140.0,
    /* 55 Cs */ 244.0,
    /* 56 Ba */ 215.0,
    /* 57 La */ 207.0,
    /* 58 Ce */ 204.0,
    /* 59 Pr */ 203.0,
    /* 60 Nd */ 201.0,
    /* 61 Pm */ 199.0,
    /* 62 Sm */ 198.0,
    /* 63 Eu */ 198.0,
    /* 64 Gd */ 196.0,
    /* 65 Tb */ 194.0,
    /* 66 Dy */ 192.0,
    /* 67 Ho */ 192.0,
    /* 68 Er */ 189.0,
    /* 69 Tm */ 190.0,
    /* 70 Yb */ 187.0,
    /* 71 Lu */ 187.0,
    /* 72 Hf */ 175.0,
    /* 73 Ta */ 170.0,
    /* 74 W  */ 162.0,
    /* 75 Re */ 151.0,
    /* 76 Os */ 144.0,
    /* 77 Ir */ 141.0,
    /* 78 Pt */ 136.0,
    /* 79 Au */ 136.0,
    /* 80 Hg */ 132.0,
    /* 81 Tl */ 145.0,
    /* 82 Pb */ 146.0,
    /* 83 Bi */ 148.0,
    /* 84 Po */ 140.0,
    /* 85 At */ 150.0,
    /* 86 Rn */ 150.0,
    /* 87 Fr */ 260.0,
    /* 88 Ra */ 221.0,
    /* 89 Ac */ 215.0,
    /* 90 Th */ 206.0,
    /* 91 Pa */ 200.0,
    /* 92 U  */ 196.0,
    /* 93 Np */ 190.0,
    /* 94 Pu */ 187.0,
    /* 95 Am */ 180.0,
    /* 96 Cm */ 169.0,
};

/// @brief Return the single-bond radius in angstrom, or the caller's
/// sentinel for a dummy atom or an element outside the measured table.
inline constexpr double covalentRadiusOr(int number, double fallback) noexcept
{
    if (number < 1 || number >= static_cast<int>(kCorderoRadiusPm.size()))
        return fallback;
    return kCorderoRadiusPm[static_cast<std::size_t>(number)] / 100.0;
}

}  // namespace gpr::geometry
