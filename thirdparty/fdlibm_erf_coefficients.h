// SPDX-License-Identifier: SunPro
// Error-function coefficients from https://netlib.org/fdlibm/s_erf.c
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunSoft, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

#ifndef GPR_THIRDPARTY_FDLIBM_ERF_COEFFICIENTS_H_
#define GPR_THIRDPARTY_FDLIBM_ERF_COEFFICIENTS_H_

#include <array>

namespace gpr::numerics::fdlibm {
inline constexpr std::array kNearZeroNumerator{
    0x1.06eba8214db68p-3,  -0x1.4cd7d691cb913p-2,  -0x1.d2a51dbd7194fp-6,
    -0x1.7a291236668e4p-8, -0x1.8ead6120016acp-16,
};
inline constexpr std::array kNearZeroDenominator{
    1.0,
    0x1.97779cddadc09p-2,
    0x1.0a54c5536cebap-4,
    0x1.4d022c4d36b0fp-8,
    0x1.15dc9221c1a10p-13,
    -0x1.09c4342a26120p-18,
};
inline constexpr std::array kNearOneNumerator{
    -0x1.359b8bef77538p-9, 0x1.a8d00ad92b34dp-2,  -0x1.7d240fbb8c3f1p-2,
    0x1.45fca805120e4p-2,  -0x1.c63983d3e28ecp-4, 0x1.22a36599795ebp-5,
    -0x1.1bf380a96073fp-9,
};
inline constexpr std::array kNearOneDenominator{
    1.0,
    0x1.b3e6618eee323p-4,
    0x1.14af092eb6f33p-1,
    0x1.2635cd99fe9a7p-4,
    0x1.02660e763351fp-3,
    0x1.bedc26b51dd1cp-7,
    0x1.88b545735151dp-7,
};
inline constexpr std::array kNearTailNumerator{
    -0x1.43412600d6435p-7, -0x1.63416e4ba7360p-1, -0x1.51e0441b0e726p+3,
    -0x1.f300ae4cba38dp+5, -0x1.44cb184282266p+7, -0x1.7135cebccabb2p+7,
    -0x1.4526557e4d2f2p+6, -0x1.3a0efc69ac25cp+3,
};
inline constexpr std::array kNearTailDenominator{
    1.0,
    0x1.3a6b9bd707687p+4,
    0x1.1350c526ae721p+7,
    0x1.b290dd58a1a71p+8,
    0x1.42b1921ec2868p+9,
    0x1.ad02157700314p+8,
    0x1.b28a3ee48ae2cp+6,
    0x1.a47ef8e484a93p+2,
    -0x1.eeff2ee749a62p-5,
};
inline constexpr std::array kFarTailNumerator{
    -0x1.4341239e86f4ap-7, -0x1.993ba70c285dep-1, -0x1.1c209555f995ap+4,
    -0x1.4145d43c5ed98p+7, -0x1.3ec881375f228p+9, -0x1.004616a2e5992p+10,
    -0x1.e384e9bdc383fp+8,
};
inline constexpr std::array kFarTailDenominator{
    1.0,
    0x1.e568b261d5190p+4,
    0x1.45cae221b9f0ap+8,
    0x1.802eb189d5118p+10,
    0x1.8ffb7688c246ap+11,
    0x1.3f219cedf3be6p+11,
    0x1.da874e79fe763p+8,
    -0x1.670e242712d62p+4,
};

inline constexpr double kErfOneAnchor = 0x1.b0ac160000000p-1;
inline constexpr double kNearZeroCorrection = 0x1.06eba8214db69p-3;

}  // namespace gpr::numerics::fdlibm

#endif  // GPR_THIRDPARTY_FDLIBM_ERF_COEFFICIENTS_H_
