#!/bin/sh
set -eu
test "$#" -eq 2
work=$(mktemp -d "${TMPDIR:-/tmp}/gpridge-readcon-round-trips.XXXXXXXX")
exec "$1" "$2" "$work/frames"
