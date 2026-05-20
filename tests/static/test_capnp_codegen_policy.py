from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_capnp_codegen_uses_matching_cpp_plugin_executable():
    meson = (ROOT / "schema/meson.build").read_text()

    assert "capnpc_cpp_ = find_program('capnpc-c++')" in meson
    assert "capnpc_cpp_.full_path()" in meson
    assert "'-o' + capnpc_cpp_.full_path() + ':'" in meson
    assert "f'-oc++:" not in meson
