import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_python_env_has_explicit_coverage_task():
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())
    python_feature = pixi["feature"]["python"]
    tasks = python_feature["tasks"]

    assert "pytest-cov" in python_feature["dependencies"]
    assert "test-coverage" in tasks

    coverage_cmd = tasks["test-coverage"]["cmd"]
    assert "pytest python/tests/ tests/static/" in coverage_cmd
    assert "--cov=python/gpr_optim" in coverage_cmd
    assert "--cov-report=term-missing" in coverage_cmd
    assert "--cov-report=xml:coverage-python.xml" in coverage_cmd
    assert "--cov-fail-under=100" in coverage_cmd
    assert tasks["test-coverage"]["depends-on"] == ["build"]


def test_python_ci_uses_coverage_task():
    workflow = (ROOT / ".github/workflows/c-cpp.yml").read_text()

    assert "pixi run -e python test-coverage" in workflow


def test_cpp_ci_generates_text_and_xml_coverage_reports():
    workflow = (ROOT / ".github/workflows/c-cpp.yml").read_text()

    assert "-Db_coverage=true" in workflow
    assert "gcovr --root ." in workflow
    assert "--txt covdir/meson-logs/coverage.txt" in workflow
    assert "--xml-pretty" in workflow
    assert "--xml covdir/meson-logs/coverage.xml" in workflow
    assert "--fail-under-line 66.5" in workflow
    assert "covdir" in workflow
    assert "covdir/meson-logs/coverage.xml" in workflow
