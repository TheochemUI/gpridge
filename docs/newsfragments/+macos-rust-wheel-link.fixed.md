macOS wheels link the bundled readcon and rgmin shared libraries so Apple’s linker sees only one Rust static runtime in each library it links.
