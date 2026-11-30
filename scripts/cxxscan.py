"""Small C++ source scanners shared by the documentation generators.

Only what the generators need: comment stripping, balanced-delimiter search,
adjacent string-literal joining and preprocessor-condition tracking. The
scanners work on the text of main_neb.cpp, main.cpp, headers and the TOML
loader; they are not a C++ parser.
"""

from __future__ import annotations

import re


def decode_literal(body: str) -> str:
    """Decode the inside of a C string literal (escapes, UTF-8 bytes)."""
    raw = body.encode("utf-8").decode("unicode_escape")
    return raw.encode("latin1").decode("utf-8")


def strip_comments(text: str) -> str:
    """Remove // and /* */ comments, keeping strings and line breaks."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"' or c == "'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(text[i : j + 1])
            i = j + 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * text.count("\n", i, j))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_close(text: str, start: int) -> int:
    """Index of the delimiter closing the one at ``start`` ((, {, [)."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    stack = [pairs[text[start]]]
    i, n = start + 1, len(text)
    while i < n:
        c = text[i]
        if c == '"' or c == "'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c in pairs:
            stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                return i
        i += 1
    raise ValueError("unbalanced delimiter")


STRING_RUN = re.compile(r'(?:\s*"(?:[^"\\\n]|\\.)*")+', re.S)
STRING_ONE = re.compile(r'"((?:[^"\\\n]|\\.)*)"')


def join_literals(text: str) -> str:
    """Concatenate every string literal in ``text`` (adjacent-literal rule)."""
    return "".join(decode_literal(m.group(1)) for m in STRING_ONE.finditer(text))


def conditions_by_line(text: str) -> list[str | None]:
    """Preprocessor condition in force on every line of ``text``.

    ``#ifdef X`` gives ``X``, its ``#else`` branch gives ``!X``; nested
    blocks join with `` && ``. Include guards and ``#if`` expressions other
    than ``defined(X)`` are not interpreted.
    """
    stack: list[tuple[str, str | None]] = []
    result: list[str | None] = []
    for line in text.split("\n"):
        s = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if|else|endif|elif)\b\s*(.*)", s)
        if m:
            kind, rest = m.groups()
            if kind in ("ifdef", "ifndef", "if"):
                name = None
                mm = re.match(r"(?:defined\s*\(\s*)?(\w+)", rest)
                if mm:
                    name = mm.group(1)
                if kind == "ifndef" and name:
                    name = "!" + name
                if kind == "if" and not re.match(r"defined\s*\(", rest):
                    name = None
                stack.append((kind, name))
            elif kind == "else" and stack:
                _, name = stack[-1]
                if name:
                    name = name[1:] if name.startswith("!") else "!" + name
                stack[-1] = ("else", name)
            elif kind == "endif" and stack:
                stack.pop()
            result.append(None)
            continue
        names = [n for _, n in stack if n]
        result.append(" && ".join(names) if names else None)
    return result


def line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index)


def split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split on ``sep`` outside strings and brackets."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"' or c == "'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            cur.append(text[i : j + 1])
            i = j + 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


def struct_members(text: str, header: str) -> dict[str, list[dict]]:
    """Members of the struct introduced by ``header`` (for example
    ``struct CliArgs {``): name -> [{type, init, cond}].

    A name appears more than once when the struct declares it under
    different preprocessor conditions.
    """
    text = strip_comments(text)
    start = text.index(header)
    open_idx = text.index("{", start)
    close_idx = find_close(text, open_idx)
    body_clean = text[open_idx + 1 : close_idx]
    conds = conditions_by_line(body_clean)
    members: dict[str, list[dict]] = {}
    stmt: list[str] = []
    depth = 0
    cond_at_start: str | None = None
    lines = body_clean.split("\n")
    for ln, line in enumerate(lines):
        if re.match(r"\s*#", line):
            continue
        i, n = 0, len(line)
        while i < n:
            c = line[i]
            if c == '"' or c == "'":
                j = i + 1
                while j < n and line[j] != c:
                    j += 2 if line[j] == "\\" else 1
                stmt.append(line[i : j + 1])
                i = j + 1
                continue
            if c in "({[":
                depth += 1
            elif c in ")}]":
                depth -= 1
            if c == ";" and depth == 0:
                _add_member(members, "".join(stmt), conds[ln])
                stmt = []
            else:
                stmt.append(c)
            i += 1
        stmt.append("\n")
    return members


def _add_member(members, stmt: str, cond) -> None:
    stmt = " ".join(stmt.split())
    if not stmt or "(" in stmt.split("=")[0] and "=" not in stmt:
        return
    m = re.match(
        r"(?P<type>.+?)\s+\**&?(?P<name>[A-Za-z_]\w*)\s*(?:=\s*(?P<init>.+))?$", stmt
    )
    if not m:
        return
    type_ = m.group("type").strip()
    if type_.startswith(
        ("using", "typedef", "struct", "enum", "friend", "static_assert")
    ):
        return
    init = m.group("init")
    members.setdefault(m.group("name"), []).append(
        {"type": type_, "init": init.strip() if init else None, "cond": cond}
    )
