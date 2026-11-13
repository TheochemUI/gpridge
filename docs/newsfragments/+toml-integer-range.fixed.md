A `.toml` configuration file that gives an integer key a float it cannot hold fails to load.
The error names the key and says whether the value is not finite, has a fraction or is out of range.
Before, a float such as `nimages = 7.8e19` reached an undefined conversion to `int64_t` in toml++.
The loader throws `gpr::io::ConfigValueRangeError`, which derives from `std::invalid_argument`.
A float for an integer field of `[oracle.parameters]` gets the same check before Cap'n Proto converts it.
A whole float within the range of the key, such as `nimages = 7.0`, loads.
