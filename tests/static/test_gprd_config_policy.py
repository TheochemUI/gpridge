from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_binary_gprd_config_requires_capnp_build_guard():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "hasBinaryConfigExtension" in main_cpp
    assert "#ifndef USE_CAPNP" in main_cpp
    assert "requires building with -Duse_capnp=true" in main_cpp
    assert "setUpProblemFromCon(cli.pos_file, cli.config_file" in main_cpp
