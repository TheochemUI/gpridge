Report the engine behind an oracle: `pot::reportEngine` collects the loaded
library path, the engine C ABI version, the capnp params arm, and the model
path with its SHA-256 digest (`gpr::sha256File`); `pot::formatEngineReport`
prints it as one line and `pot::recordEngineProvenance` writes it into the
tracking run as `engine.*` parameters.
