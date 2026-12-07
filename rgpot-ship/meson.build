# Prefix bytes for the SONAME copy. This directory keeps the output
# basename identical to the build-root copy without colliding with it.
# custom_target records the installed path, so meson uninstall removes
# the file. An install-script copy is not in that record.
foreach _item : _rgpot_prefix_copies
    cinstall_targets += custom_target(
        'prefix_' + _item[1].underscorify(),
        input: _item[0],
        output: _item[1],
        command: [_relocate_shipped, '--origin-only', '@INPUT@', '@OUTPUT@'],
        env: environment({'MESON_BUILD_ROOT': meson.project_build_root()}),
        build_by_default: true,
        install: true,
        install_dir: get_option('libdir'),
    )
endforeach
