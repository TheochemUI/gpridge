from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "orgmode"


def _org(path: str) -> str:
    return (DOCS / path).read_text()


def test_docs_index_keeps_diataxis_sections_and_docs_guide():
    index = _org("index.org")

    assert ":caption: Tutorial" in index
    assert ":caption: How-to" in index
    assert ":caption: Guide" in index
    assert ":caption: Reference" in index
    assert "contributing/docs" in index


def test_first_dimer_tutorial_uses_current_ase_driver_contract():
    tutorial = _org("tutorials/first_gp_dimer.org")

    assert "oracle=\"muller_brown\"" not in tutorial
    assert "from ase.calculators.emt import EMT" in tutorial
    assert "oracle = EMT()" in tutorial
    assert "GPDimer(atoms, oracle=oracle, gp=gp)" in tutorial
    assert "gp.n_observations" in tutorial


def test_tutorials_do_not_teach_nonexistent_gp_counters():
    for path in [
        "tutorial_muller_brown.org",
        "tutorials/first_gp_dimer.org",
        "howto_gpneb.org",
        "usage.org",
    ]:
        text = _org(path)
        assert "gp.training_observations" not in text
        assert "gp.predicted_calls" not in text


def test_docs_style_guide_declares_org_to_rst_shibuya_flow():
    guide = _org("contributing/docs.org")

    assert "docs/orgmode/" in guide
    assert "docs/source/" in guide
    assert "pixi run -e docs mkrst" in guide
    assert "pixi run -e docs sphinxbld" in guide
    assert "Shibuya" in guide
