The TOML reader registers a single setter per field and applies only values
supplied by the user. It resolves aliases through rgconf and matches enum
names to the Cap'n Proto schema. Canonical spellings such as gpAie and
expectedImprovement work alongside gp_aie and ei.
