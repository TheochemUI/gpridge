#!/usr/bin/env python3
"""Regression tests for the newsfragment checker."""

from check_newsfragments import fragment_name_error


def test_fragment_stem_is_an_issue_or_orphan_topic() -> None:
    types = {"fixed"}
    assert fragment_name_error("391.fixed.md", types) is None
    assert fragment_name_error("+callback-reentrancy.fixed.md", types) is None
    assert (
        fragment_name_error("391-callback-reentrancy.fixed.md", types)
        == "stem must be a numeric issue id or a +orphan topic"
    )
