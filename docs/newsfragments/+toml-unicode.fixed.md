A bare key with non-ASCII letters in a `.toml` configuration file, such as `bÞҤd_`, gets a parse error instead of reaching an unreachable branch in the toml++ Unicode classifier.
toml++ now comes from a wrap that pins the source archive of a commit on the toml++ master branch that fixes the classifier, in place of the vendored toml++ 3.4.0 header.
