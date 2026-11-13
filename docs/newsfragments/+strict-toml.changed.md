A `.toml` configuration file with a key that gprn does not read, such as a misspelled option, now fails to load with an error that names the key.
Before, the loader ignored such a key and the option kept its default.
