import importlib.util
import re
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[2]
RUN_LOCAL_NP6_CAMPAIGN = ROOT / "scripts/run_local_np6_campaign.py"


def _load_runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_local_np6_campaign", RUN_LOCAL_NP6_CAMPAIGN
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_campaign_output_dir_uses_hex_timestamp():
    runner = _load_runner()

    out_dir = runner.default_campaign_out_dir("baker", stamp="1a2b3c")

    assert out_dir == Path("/tmp/gpr_optim_baker_1a2b3c")


def test_campaign_timestamp_is_lowercase_hex():
    runner = _load_runner()

    stamp = runner.hex_time_stamp()

    assert re.fullmatch(r"[0-9a-f]+", stamp)


def test_explicit_campaign_output_dir_is_preserved(tmp_path):
    runner = _load_runner()
    explicit = tmp_path / "named-run"

    out_dir = runner.resolve_campaign_out_dir("hermes", explicit)

    assert out_dir == explicit
