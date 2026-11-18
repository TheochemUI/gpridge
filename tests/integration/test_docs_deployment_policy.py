"""Documentation deployment requires the public main branch and an explicit opt-in."""

import ast
from pathlib import Path
import re
from runpy import run_path
import unittest

ROOT = Path(__file__).resolve().parents[2]


def deployment_condition(
    visibility="public", event="push", ref="refs/heads/main", enabled="true"
):
    workflow = (ROOT / ".github/workflows/docbuilder.yml").read_text()
    job = re.search(
        r"(?ms)^  deploy:\n(.*?)(?=^  [A-Za-z_][\w-]*:|\Z)", workflow
    ).group(1)
    expression = re.search(r"(?m)^    if: >-\n((?:      .*\n)+)", job).group(1)
    context = {
        "github.event.repository.visibility": visibility,
        "github.event_name": event,
        "github.ref": ref,
        "vars.DOCS_DEPLOY": enabled,
    }
    for name, value in context.items():
        expression = expression.replace(name, repr(value))
    expression = (
        " ".join(expression.split()).replace("&&", " and ").replace("||", " or ")
    )
    tree = ast.parse(expression, mode="eval")
    allowed = (
        ast.Expression,
        ast.BoolOp,
        ast.Compare,
        ast.And,
        ast.Or,
        ast.Eq,
        ast.Constant,
    )
    if any(not isinstance(node, allowed) for node in ast.walk(tree)):
        raise ValueError("unsupported deployment condition")
    return eval(compile(tree, "deployment condition", "eval"), {"__builtins__": {}})


class DocumentationDeploymentTest(unittest.TestCase):
    def test_public_opted_in_main_push_deploys(self):
        self.assertTrue(deployment_condition())

    def test_public_opted_in_main_manual_run_deploys(self):
        self.assertTrue(deployment_condition(event="workflow_dispatch"))

    def test_private_repository_keeps_deployment_off(self):
        for event in ("push", "workflow_dispatch"):
            with self.subTest(event=event):
                self.assertFalse(
                    deployment_condition(visibility="private", event=event)
                )

    def test_other_refs_keep_deployment_off(self):
        version = run_path(str(ROOT / "scripts/project_version.py"))[
            "project_version"
        ]()
        for ref in (
            "refs/heads/develop",
            f"refs/tags/v{version}",
            "refs/pull/1/merge",
        ):
            with self.subTest(ref=ref):
                self.assertFalse(
                    deployment_condition(event="workflow_dispatch", ref=ref)
                )

    def test_other_events_keep_deployment_off(self):
        for event in ("pull_request", "pull_request_target", "schedule"):
            with self.subTest(event=event):
                self.assertFalse(deployment_condition(event=event))

    def test_repository_variable_controls_deployment(self):
        for enabled in ("false", "", None):
            with self.subTest(enabled=enabled):
                self.assertFalse(
                    deployment_condition(event="workflow_dispatch", enabled=enabled)
                )

    def test_build_checks_are_deployment_dependencies(self):
        workflow = (ROOT / ".github/workflows/docbuilder.yml").read_text()
        job = workflow.split("\n  deploy:\n", 1)[1]
        names = (
            re.search(r"needs: \[([^\]]+)\]", job).group(1).replace(" ", "").split(",")
        )
        self.assertEqual(set(names), {"docs_checks", "examples", "build"})


if __name__ == "__main__":
    unittest.main()
