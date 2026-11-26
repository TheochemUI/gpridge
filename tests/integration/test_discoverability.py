# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Keep discoverability metadata, contributor guides, codemeta.json, and docs SEO synchronized."""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from project_version import project_version  # noqa: E402


class ContributorGuideTest(unittest.TestCase):
    def test_development_guide_exists_and_referenced_paths_exist(self):
        guide = ROOT / "docs/maintainer/development.md"
        self.assertTrue(guide.is_file())
        text = guide.read_text(encoding="utf-8")

        for required in (
            "bench/determinism",
            "44 UMA cells",
            "band.con",
            "gpr/capi/gpr_optim_c.h",
            "abi/gpr_optim_c.symbols",
            "schema/params.capnp",
            "towncrier",
            "Conventional Commits",
            "one logical change per commit",
        ):
            self.assertIn(required, text)

        # Every explicit repo path token in backticks (without wildcards or placeholders) exists.
        path_tokens = re.findall(
            r"`((?:gpr|backend|data_types|structures|managers|python|fortran|rust|julia|r|schema|abi|tests|bench|benchmarks|bench_data|docs|proofs|formal|packaging|easybuild|eessi|scripts|tools|subprojects|thirdparty|\.github)/[A-Za-z0-9_./+-]+)`",
            text,
        )
        self.assertGreater(len(path_tokens), 15)
        for rel in path_tokens:
            if "*" in rel or "<" in rel:
                continue
            target = ROOT / rel.rstrip("/")
            self.assertTrue(
                target.exists(), f"development guide references missing path: {rel}"
            )

    def test_maintainer_pages_reference_existing_repo_paths(self):
        # Only file names (with an extension) are checked: directories such as
        # docs/build are generated output and absent from a clean checkout.
        path_token = re.compile(
            r"`((?:bench|benchmarks|bench_data|docs|scripts|tests)/[A-Za-z0-9_./+-]+\.[A-Za-z0-9]+)`"
        )
        for page in sorted((ROOT / "docs/maintainer").glob("*.md")):
            text = page.read_text(encoding="utf-8")
            for rel in path_token.findall(text):
                if "*" in rel or "<" in rel:
                    continue
                with self.subTest(page=page.name, path=rel):
                    self.assertTrue(
                        (ROOT / rel.rstrip("/")).exists(),
                        f"{page.name} references missing path: {rel}",
                    )

    def test_development_guide_pixi_environments_and_tasks_exist(self):
        manifest = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
        envs = {"default", *manifest.get("environments", {}).keys()}
        all_tasks: set[str] = set(manifest.get("tasks", {}).keys())
        all_deps: set[str] = set(manifest.get("dependencies", {}).keys())
        for feat in manifest.get("feature", {}).values():
            all_tasks.update(feat.get("tasks", {}).keys())
            all_deps.update(feat.get("dependencies", {}).keys())

        known_bins = {"meson", "python", "bash", *all_deps}
        text = (ROOT / "docs/maintainer/development.md").read_text(encoding="utf-8")
        for match in re.finditer(
            r"pixi run(?:\s+--locked)?\s+-e\s+([A-Za-z0-9_-]+)\s+([A-Za-z0-9_-]+)",
            text,
        ):
            env_name, cmd_name = match.groups()
            self.assertIn(
                env_name, envs, f"unknown pixi env {env_name!r} in development guide"
            )
            self.assertTrue(
                cmd_name in all_tasks or cmd_name in known_bins,
                f"unknown pixi task/command {cmd_name!r} in development guide",
            )

    def test_development_guide_is_linked_from_both_entry_points(self):
        guide = ROOT / "docs/maintainer/development.md"
        self.assertTrue(guide.is_file())
        for entry in ("README.md", "CONTRIBUTING.md"):
            with self.subTest(entry=entry):
                self.assertIn(
                    "docs/maintainer/development.md",
                    (ROOT / entry).read_text(encoding="utf-8"),
                )

    def test_pixi_manifest_sympy_comment_matches_dependencies(self):
        manifest_path = ROOT / "pixi.toml"
        with manifest_path.open("rb") as handle:
            manifest = tomllib.load(handle)
        self.assertIn("sympy", manifest["dependencies"])
        raw = manifest_path.read_text(encoding="utf-8")
        self.assertNotIn("SymPy is not a workspace dependency", raw)


class AgentsGuideTest(unittest.TestCase):
    def test_agents_guide_covers_build_abi_and_bindings(self):
        guide = ROOT / "AGENTS.md"
        self.assertTrue(guide.is_file())
        text = guide.read_text(encoding="utf-8")
        for required in (
            "-Dwith_tests=true",
            "-Duse_hdf5=false",
            "H5Fis_accessible",
            "meson compile -C builddir",
            "meson test -C builddir --list",
            "test_capi_abi_symbols",
            "GPR_C_ABI_MAJOR",
            "abi/gpr_optim_c.symbols",
            "Conventional Commits",
            "docs/maintainer/github-settings.md",
            "scripts/gen_llms_txt.py",
            "llms-full.txt",
            "SoftwareSourceCode",
            "fortran/gpr_optim.f90",
            "rust/gpr_optim-sys/",
            "julia/GPRidge.jl/",
            "r/gpridge/",
            "python/gpr_optim/_core.cpp",
        ):
            self.assertIn(required, text)

        lowered = text.lower()
        for banned in ("chatgpt", "claude", "copilot", "cursor"):
            self.assertNotIn(banned, lowered)

        fences = re.findall(r"^```bash([^\n]*)\n", text, re.MULTILINE)
        self.assertGreaterEqual(len(fences), 4)
        for header in fences:
            self.assertIn(":eval no", header)
            self.assertIn(":why", header)

        path_tokens = re.findall(
            r"`((?:gpr|backend|data_types|structures|managers|python|fortran|rust|julia|r|schema|abi|tests|bench|benchmarks|bench_data|docs|proofs|formal|packaging|easybuild|eessi|scripts|tools|subprojects|thirdparty|\.github)/[A-Za-z0-9_./+-]+)`",
            text,
        )
        self.assertGreater(len(path_tokens), 15)
        for rel in path_tokens:
            target = ROOT / rel.rstrip("/")
            self.assertTrue(
                target.exists(), f"AGENTS.md references missing path: {rel}"
            )

        dev = (ROOT / "docs/maintainer/development.md").read_text(encoding="utf-8")
        self.assertIn("AGENTS.md", dev)


class CodemetaAndJsonLdTest(unittest.TestCase):
    def test_codemeta_matches_citation_cff(self):
        codemeta_path = ROOT / "codemeta.json"
        self.assertTrue(codemeta_path.is_file())
        data = json.loads(codemeta_path.read_text(encoding="utf-8"))
        self.assertEqual(data["@type"], "SoftwareSourceCode")
        self.assertEqual(data["version"], project_version())
        self.assertEqual(
            data["codeRepository"], "https://github.com/TheochemUI/gpridge"
        )
        self.assertIn("MIT", data["license"])
        self.assertEqual(
            [(a["givenName"], a["familyName"]) for a in data["author"]],
            [("Rohit", "Goswami"), ("Maxim", "Masterov"), ("Satish", "Kamath")],
        )

        if shutil.which("cffconvert"):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "gen_codemeta.py"), "--check"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_sphinx_conf_jsonld_robots_and_og_card(self):
        # Validate PNG dimensions via IHDR chunk (no third-party libraries needed).
        og_png = ROOT / "docs" / "source" / "_static" / "og-image.png"
        self.assertTrue(og_png.is_file())
        raw = og_png.read_bytes()
        self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
        width, height, _bit_depth, color_type = struct.unpack(">IIBB", raw[16:26])
        self.assertEqual((width, height), (1200, 630))
        self.assertEqual(color_type, 2)  # opaque RGB

        robots = (ROOT / "docs" / "source" / "_extra" / "robots.txt").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "Sitemap: https://theochemui.github.io/gpridge/sitemap.xml", robots
        )

        try:
            import yaml  # noqa: F401
        except ImportError:
            return

        conf_ns: dict[str, object] = {
            "__file__": str(ROOT / "docs" / "source" / "conf.py")
        }
        exec(
            (ROOT / "docs" / "source" / "conf.py").read_text(encoding="utf-8"),
            conf_ns,
        )
        self.assertIn("sphinxext.opengraph", conf_ns["extensions"])
        self.assertIn("_extra", conf_ns["html_extra_path"])
        self.assertEqual(conf_ns["ogp_site_name"], "GPRidge")

        jsonld = json.loads(str(conf_ns["_SOFTWARE_JSONLD"]))
        self.assertEqual(jsonld["@context"], "https://schema.org")
        self.assertEqual(jsonld["@type"], "SoftwareSourceCode")
        self.assertEqual(jsonld["name"], "GPRidge")
        self.assertEqual(jsonld["version"], project_version())
        self.assertEqual(
            jsonld["codeRepository"], "https://github.com/TheochemUI/gpridge"
        )
        self.assertIn("MIT", jsonld["license"])
        self.assertIn("C++", jsonld["programmingLanguage"])
        self.assertIn("Python", jsonld["programmingLanguage"])
        cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
        self.assertEqual(
            [a["name"] for a in jsonld["author"]],
            [f"{a['given-names']} {a['family-names']}" for a in cff["authors"]],
        )
        self.assertEqual(jsonld["citation"]["identifier"], "arXiv:2611.20591")
        self.assertEqual(jsonld["citation"]["url"], "https://arxiv.org/abs/2611.20591")

        build_index = ROOT / "docs" / "build" / "index.html"
        if build_index.is_file():
            html_text = build_index.read_text(encoding="utf-8")
            self.assertIn('<script type="application/ld+json">', html_text)
            self.assertIn('"@type": "SoftwareSourceCode"', html_text)
            self.assertIn('property="og:site_name" content="GPRidge"', html_text)
            self.assertIn('property="og:description"', html_text)
            self.assertIn('property="og:image"', html_text)
            self.assertIn(
                'name="twitter:card" content="summary_large_image"', html_text
            )
            self.assertIn('name="twitter:title"', html_text)
            self.assertIn('name="twitter:description"', html_text)
            self.assertTrue((ROOT / "docs" / "build" / "robots.txt").is_file())
            self.assertTrue((ROOT / "docs" / "build" / "sitemap.xml").is_file())
            self.assertTrue((ROOT / "docs" / "build" / "llms.txt").is_file())
            self.assertTrue((ROOT / "docs" / "build" / "llms-full.txt").is_file())


class PackageAndReadmeMetadataTest(unittest.TestCase):
    def test_pyproject_urls_keywords_and_classifiers(self):
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        proj = pyproject["project"]
        urls = proj["urls"]
        for key in (
            "Homepage",
            "Documentation",
            "Repository",
            "Issues",
            "Changelog",
            "Paper",
        ):
            self.assertIn(key, urls)
            self.assertTrue(urls[key].startswith("https://"))
        self.assertIn("2611.20591", urls["Paper"])
        for kw in (
            "gpridge",
            "gaussian process regression",
            "nudged elastic band",
            "minimum energy path",
            "saddle point search",
            "dimer method",
            "machine-learned potentials",
        ):
            self.assertIn(kw, proj["keywords"])
        self.assertGreaterEqual(len(proj["classifiers"]), 18)

    def test_native_manifests_carry_discoverability_metadata(self):
        fpm = tomllib.loads((ROOT / "fpm.toml").read_text(encoding="utf-8"))
        self.assertEqual(fpm["license"], "MIT")
        self.assertTrue(fpm["homepage"].startswith("https://"))
        self.assertGreaterEqual(len(fpm["keywords"]), 5)
        self.assertGreaterEqual(len(fpm["categories"]), 2)

        cargo = tomllib.loads(
            (ROOT / "rust" / "gpr_optim-sys" / "Cargo.toml").read_text(encoding="utf-8")
        )["package"]
        self.assertTrue(cargo["homepage"].startswith("https://"))
        self.assertTrue(cargo["documentation"].startswith("https://"))
        self.assertEqual(cargo["repository"], "https://github.com/TheochemUI/gpridge")
        self.assertLessEqual(len(cargo["keywords"]), 5)
        for kw in cargo["keywords"]:
            self.assertLessEqual(len(kw), 20)
        self.assertLessEqual(len(cargo["categories"]), 5)

        julia = tomllib.loads(
            (ROOT / "julia" / "GPRidge.jl" / "Project.toml").read_text(encoding="utf-8")
        )
        self.assertEqual(len(julia["authors"]), 3)

        r_desc = (ROOT / "r" / "gpridge" / "DESCRIPTION").read_text(encoding="utf-8")
        self.assertIn("URL:", r_desc)
        self.assertIn(
            "BugReports: https://github.com/TheochemUI/gpridge/issues", r_desc
        )
        self.assertIn("https://arxiv.org/abs/2611.20591", r_desc)

        meson_text = (ROOT / "meson.build").read_text(encoding="utf-8")
        self.assertIn("license: 'MIT'", meson_text)

    def test_readme_plain_description_and_history(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        top = readme.split("# About", 1)[0]
        for term in (
            "Gaussian process regression",
            "nudged elastic band",
            "minimum energy path",
            "saddle point search",
            "dimer method",
            "machine-learned potentials",
        ):
            self.assertIn(term, top, f"README top description missing {term!r}")
        self.assertIn("June 2020", readme)
        self.assertIn("Maxim Masterov", readme)
        self.assertIn("Satish Kamath", readme)
        self.assertIn("October 2020", readme)
        self.assertNotIn("eOn", readme)

    def test_github_settings_suggestions_respect_github_limits(self):
        settings = (ROOT / "docs" / "maintainer" / "github-settings.md").read_text(
            encoding="utf-8"
        )
        blocks = re.findall(r"```text\n(.*?)\n\s*```", settings, re.DOTALL)
        self.assertGreaterEqual(len(blocks), 2)
        description = blocks[0].strip()
        self.assertLessEqual(len(description), 350)
        self.assertNotIn("\n", description)

        topics = re.findall(r"^\d+\.\s+`([^`]+)`$", settings, re.MULTILINE)
        self.assertGreaterEqual(len(topics), 10)
        self.assertLessEqual(len(topics), 20)
        for topic in topics:
            self.assertRegex(topic, r"^[a-z0-9][a-z0-9-]{0,49}$")


if __name__ == "__main__":
    unittest.main()
