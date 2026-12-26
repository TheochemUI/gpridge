The legacy dimer reader validates the binary layout and translates it through
the shared Cap'n Proto reader before updating any runtime settings. Both
readers reject nonregular binary inputs without waiting for a pipe writer.
