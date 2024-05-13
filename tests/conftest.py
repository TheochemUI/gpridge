import subprocess
from pathlib import Path
import pytest

@pytest.fixture(scope="session")
def gitroot():
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True
    )
    git_root_path = Path(result.stdout.decode("utf-8").strip())
    yield git_root_path

@pytest.fixture(scope="session")
def test_refdat(gitroot):
    yield gitroot / "tests" / "reference"
