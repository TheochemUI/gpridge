Source distributions select their packaged Rust crate cache for every Meson
subproject, so plain pip builds work with Cargo offline and an empty external
cache, without requiring the platform wheel wrappers.
