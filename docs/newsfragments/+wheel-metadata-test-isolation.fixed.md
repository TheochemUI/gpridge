The wheel metadata test now resolves its declared build tools outside the
checkout, fails clearly when they are unavailable, and avoids rebuilding a
wheel in coverage and cibuildwheel jobs that already exercise built artifacts.
