"""Documentation shells and Python blocks share the selected interpreter."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import tempfile
import unittest
import venv


ROOT = Path(__file__).resolve().parents[2]
RUNNER = runpy.run_path(str(ROOT / "scripts" / "run_doc_examples.py"))


class DocExampleRunnerTest(unittest.TestCase):
    def test_failed_shell_reports_redirected_logs(self):
        with tempfile.TemporaryDirectory(prefix="gpr-doc-failure-") as temporary:
            page = Path(temporary) / "example.org"
            page.write_text(
                "#+begin_src bash\nmkdir logs\n"
                "printf 'oracle termination detail\\n' > logs/search.log\n"
                "false\n#+end_src\n"
            )
            output = io.StringIO()
            with redirect_stdout(output):
                result = RUNNER["run_page"](
                    page, None, sys.executable, False, False, False
                )
            self.assertEqual(result, (0, 0, 1))
            self.assertIn("logs/search.log:", output.getvalue())
            self.assertIn("oracle termination detail", output.getvalue())

    def test_shell_python_uses_the_selected_virtual_environment(self):
        with tempfile.TemporaryDirectory(prefix="gpr-doc interpreter ") as temporary:
            work = Path(temporary)
            environment = work / "environment"
            venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
            interpreter = environment / "bin" / "python"
            purelib = Path(
                subprocess.check_output(
                    [
                        str(interpreter),
                        "-I",
                        "-c",
                        'import sysconfig; print(sysconfig.get_path("purelib"))',
                    ],
                    text=True,
                ).strip()
            )
            (purelib / "doc_interpreter_probe.py").write_text('VALUE = "selected"\n')
            bindir = work / ".bin"
            bindir.mkdir()
            session = RUNNER["Session"](
                work / "example.org", work, bindir, None, str(interpreter), False
            )
            probe = (
                "import doc_interpreter_probe, json, sys; "
                "print(json.dumps([sys.prefix, doc_interpreter_probe.VALUE]))"
            )
            try:
                for executable in ("python", "python3"):
                    with self.subTest(executable=executable):
                        block = RUNNER["Block"](
                            work / "example.org",
                            1,
                            "bash",
                            "shell",
                            "",
                            f"{executable} -c {shlex.quote(probe)}",
                        )
                        ok, output = session.run_shell(block)
                        self.assertTrue(ok, output)
                        self.assertEqual(
                            json.loads(output), [str(environment), "selected"]
                        )
            finally:
                session.close()

    def test_native_routing_retains_input_generators_and_driver_commands(self):
        with tempfile.TemporaryDirectory(prefix="gpr-doc-routing-") as temporary:
            page = Path(temporary) / "example.org"
            page.write_text(
                "#+begin_src bash\npython -m gpr_optim.wheel_smoke\n#+end_src\n"
                "#+begin_src bash\npython3 - <<'PY'\nprint('input')\nPY\n#+end_src\n"
                "#+begin_src bash\ngprn --help\n#+end_src\n"
                "#+begin_src python\nimport gpr_optim\n#+end_src\n"
            )
            self.assertEqual(len(RUNNER["runnable_blocks"](page, False)), 4)
            native = RUNNER["runnable_blocks"](page, True)
            self.assertEqual(len(native), 2)
            self.assertIn("print('input')", native[0].body)
            self.assertEqual(native[1].body.strip(), "gprn --help")

    def test_prefix_help_includes_rust_blocks(self):
        help_text = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts" / "run_doc_examples.py"), "--help"],
            text=True,
        )
        self.assertIn(
            "C, C++, Fortran and Rust blocks", " ".join(help_text.split())
        )

    def test_postprocessing_waits_for_an_unavailable_native_producer(self):
        result, output = self.run_page(
            "#+begin_src bash\n"
            "gprn input.toml\n"
            "#+end_src\n"
            "#+begin_src bash\n"
            "test -s band.con\n"
            "#+end_src\n"
        )
        self.assertEqual(result, (0, 2, 0), output)

    def run_page(self, text, suffix=".org"):
        with tempfile.TemporaryDirectory(prefix="gpr-doc-listing-") as temporary:
            page = Path(temporary) / f"example{suffix}"
            page.write_text(text)
            output = io.StringIO()
            with redirect_stdout(output):
                result = RUNNER["run_page"](
                    page, None, sys.executable, False, False, False
                )
            return result, output.getvalue()

    def test_output_listing_is_asserted_against_the_block(self):
        page = (
            "#+begin_src bash\nprintf 'E = -1.2346 eV\\ncalls 12\\n'\n#+end_src\n"
            "#+DOC_OUTPUT:\n#+begin_example\nE = -1.2346 eV\ncalls 12\n#+end_example\n"
        )
        result, _ = self.run_page(page)
        self.assertEqual(result, (2, 0, 0))

    def test_stale_output_listing_fails(self):
        page = (
            "#+begin_src bash\nprintf 'calls 12\\n'\n#+end_src\n"
            "#+DOC_OUTPUT:\n#+begin_example\ncalls 7\n#+end_example\n"
        )
        result, output = self.run_page(page)
        self.assertEqual(result[2], 1)
        self.assertIn("line not in the output: 'calls 7'", output)

    def test_listing_numbers_agree_to_the_printed_precision(self):
        token = RUNNER["token_matches"]
        self.assertTrue(token("0.2500", "0.2500"))
        self.assertTrue(token("0.2500", "0.25004"))
        self.assertTrue(token("0.2500", "0.2501"))
        self.assertFalse(token("0.2500", "0.2502"))
        self.assertTrue(token("1.5e-04", "1.5e-04"))
        self.assertFalse(token("1.5e-04", "1.7e-04"))
        self.assertTrue(token("12", "12"))
        self.assertFalse(token("12", "13"))
        self.assertFalse(token("12", "12.0"))

    def test_listing_placeholders_stand_for_one_value(self):
        line = RUNNER["line_matches"]
        self.assertTrue(
            line("wall <s>s across <n> calls", "wall 4.6e-05s across 30 calls")
        )
        self.assertFalse(
            line("wall <s>s across <n> calls", "wall fast across 30 calls")
        )
        self.assertTrue(line("gpr_optim <version>", "gpr_optim 1.12.0"))
        self.assertTrue(line("calls=<positive integer>", "calls=3"))
        self.assertFalse(line("calls=<positive integer>", "calls=0"))
        self.assertFalse(line("a b", "a b c"))

    def test_listing_elision_and_ansi_codes(self):
        page = (
            "#+begin_src bash\nprintf '\\033[1mtitle\\033[0m\\nx\\ny\\nlast 1\\n'\n#+end_src\n"
            "#+DOC_OUTPUT:\n#+begin_example\ntitle\n...\nlast 1\n#+end_example\n"
        )
        result, _ = self.run_page(page)
        self.assertEqual(result, (2, 0, 0))

    def test_markdown_fences_and_file_blocks(self):
        page = (
            "```sh\ncat > in.txt <<'EOF'\nx\nEOF\n```\n\n"
            "```toml :file settings.toml\nkey = 1\n```\n\n"
            "```sh :eval no :why needs a network\nfalse\n```\n\n"
            "```sh\ngrep -q 'key = 1' settings.toml\n```\n"
        )
        result, _ = self.run_page(page, ".md")
        self.assertEqual(result[2], 0)
        self.assertGreaterEqual(result[0], 3)

    def test_unjustified_skipped_block_fails_the_lint(self):
        with tempfile.TemporaryDirectory(prefix="gpr-doc-lint-") as temporary:
            page = Path(temporary) / "example.org"
            page.write_text("#+begin_src bash :eval no\nfalse\n#+end_src\n")
            self.assertNotEqual(RUNNER["lint"]([page]), 0)

    def test_inventory_classifies_every_block(self):
        with tempfile.TemporaryDirectory(prefix="gpr-doc-inventory-") as temporary:
            page = Path(temporary) / "example.org"
            page.write_text(
                "#+begin_src bash\ntrue\n#+end_src\n"
                "#+begin_src bash :eval no :why needs a cluster\ntrue\n#+end_src\n"
            )
            kinds = [RUNNER["classify"](b) for b in RUNNER["blocks_of"](page)]
            self.assertEqual(len(kinds), 2)
            self.assertNotEqual(kinds[0], kinds[1])


if __name__ == "__main__":
    unittest.main()
