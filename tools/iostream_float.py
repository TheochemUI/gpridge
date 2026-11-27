# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""One token for a C / iostream defaultfloat number.

The grammar is the decimal form iostream prints and strtod accepts:
an optional sign, an integer, a fraction, or an exponent, and the
non-finite spellings nan and inf. Readers of a printed barrier share
this string so a whole number, a tiny barrier, and a nan do not take
three different paths.
"""

from __future__ import annotations

import math

# Sign, integer, fraction, exponent, nan, inf. ASCII digits only.
# One line so the shell readers load this same token.
IOSTREAM_FLOAT = r"[+-]?(?:[Nn][Aa][Nn]|[Ii][Nn][Ff](?:[Ii][Nn][Ii][Tt][Yy])?|(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?)"


def finite_or_missing(token: str) -> float | None:
    """The printed number, or None when it is nan or inf."""
    value = float(token)
    if not math.isfinite(value):
        return None
    return value
