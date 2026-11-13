The potential factory compiles with clang.
With clang, a `capnp::word` can be neither copied nor moved, so a `std::vector` of words cannot be resized, and the factory now keeps a Cap'n Proto potential configuration in a `kj::Array<capnp::word>`.
