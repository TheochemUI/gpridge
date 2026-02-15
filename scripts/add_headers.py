#!/usr/bin/env python3

import argparse
import os
import re

HEADER_TEXT = {
    "//": """\
// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

""",
    "#": """\
# SPDX-License-Identifier: MIT
# Copyright (c) 2022 Theochem @ Háskóli Íslands
# See LICENSE for details.

""",
    "!": """\
! SPDX-License-Identifier: MIT
! Copyright (c) 2022 Theochem @ Háskóli Íslands
! See LICENSE for details.

""",
}

# Pattern to match the old verbose BEGIN_HEADER/END_HEADER blocks
OLD_HEADER_RE = {
    cchar: re.compile(
        rf"^{re.escape(cchar)} BEGIN_HEADER.*?{re.escape(cchar)} END_HEADER\n+",
        re.DOTALL | re.MULTILINE,
    )
    for cchar in HEADER_TEXT
}

# Pattern to match the new SPDX header (to avoid double-adding)
SPDX_RE = re.compile(r"SPDX-License-Identifier", re.MULTILINE)


def add_headers(directories, file_types, cchar):
    header = HEADER_TEXT[cchar]
    old_re = OLD_HEADER_RE[cchar]

    for directory in directories:
        for root, dirs, files in os.walk(directory):
            for filename in files:
                if not any(filename.endswith(ext) for ext in file_types):
                    continue
                filepath = os.path.join(root, filename)
                with open(filepath, "r") as f:
                    content = f.read()

                # Already has SPDX header
                if SPDX_RE.search(content):
                    continue

                # Replace old verbose header if present
                if old_re.search(content):
                    content = old_re.sub(header, content)
                else:
                    content = header + content

                with open(filepath, "w") as f:
                    f.write(content)

        print(f"Headers updated in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add SPDX headers to source files.")
    parser.add_argument("--dirs", type=str, required=True, nargs="+")
    parser.add_argument("--ftypes", type=str, required=True,
                        help="Comma-separated file extensions")
    parser.add_argument("--cchar", type=str, default="//",
                        choices=["//", "#", "!"])
    args = parser.parse_args()
    add_headers(args.dirs, args.ftypes.split(","), args.cchar)
