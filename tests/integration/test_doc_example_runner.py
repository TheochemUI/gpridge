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


if __name__ == "__main__":
    unittest.main()
