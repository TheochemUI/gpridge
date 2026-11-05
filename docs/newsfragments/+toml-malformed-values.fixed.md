A `.toml` configuration file with an array element that starts with a terminator, such as the `}` in `a=[}`, or with an incomplete date-time, such as `1987-03-16 1#`, gets a parse error.
toml++ 3.4.0 did not expect either, so a build with assertions aborted on it and a build without them had undefined behavior.
