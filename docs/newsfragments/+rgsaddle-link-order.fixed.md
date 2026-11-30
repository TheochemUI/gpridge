Meson records the generated rgsaddle shared library as a dependency of every consumer, so clean parallel builds can link the Cap’n Proto schema after Cargo produces the library.
