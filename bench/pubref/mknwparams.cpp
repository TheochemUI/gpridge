// Serialize the exact NWChemParams message the fleet binary sends for the
// Hermes cells, so the published-reference driver's oracle is bit-identical
// to the fleet's. Mirrors main.cpp's normalizeNwchemRecipe for theory=scf.
//
// Usage: mknwparams <multiplicity> <out.bin>
#include <capnp/message.h>
#include <capnp/serialize.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "Potentials.capnp.h"

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <multiplicity> <out.bin>\n", argv[0]);
        return 2;
    }
    const int mult = std::atoi(argv[1]);

    ::capnp::MallocMessageBuilder msg;
    auto params = msg.initRoot<::NWChemParams>();
    params.setBasis("3-21G");
    params.setTheory("scf");
    params.setScfType(mult > 1 ? "uhf" : "rhf");
    params.setCharge(0);
    params.setMultiplicity(mult);

    std::string block = "scf\n  maxiter 200\n  thresh 1e-08\n";
    if (mult > 1)
        block += "  uhf\n  nopen " + std::to_string(mult - 1) + "\n";
    block += "end\n";
    auto blocks = params.initInputBlocks(1);
    blocks.set(0, block);

    const auto words = ::capnp::messageToFlatArray(msg);
    std::ofstream out(argv[2], std::ios::binary);
    out.write(reinterpret_cast<const char*>(words.begin()),
              static_cast<std::streamsize>(words.size() *
                                           sizeof(::capnp::word)));
    if (!out) {
        std::fprintf(stderr, "write failed\n");
        return 1;
    }
    std::printf("wrote %s (%zu bytes, mult=%d)\n", argv[2],
                words.size() * sizeof(::capnp::word), mult);
    return 0;
}
