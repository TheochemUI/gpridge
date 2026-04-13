#!/usr/bin/env bash
# Bootstrap cvmfsexec + EESSI for the gpr_optim EESSI overlay.
#
# Produces a working /cvmfs/software.eessi.io mount reachable through
# $CVMFSEXEC_DIR/cvmfsexec. Covers three gotchas that bite anyone running
# a modern rolling distro (Arch in particular):
#   1. Arch's libfuse3 has SONAME libfuse3.so.4 (v4 ABI); EESSI's
#      cvmfs-fuse3 RPM is linked against libfuse3.so.3. Extract an el9
#      fuse3-libs into cvmfsexec's dist/ so the bundled cvmfs-fuse3 has
#      a real libfuse3.so.3 at the matching ABI.
#   2. The public key file shipped by some older makedist runs is a
#      14-byte "404: Not Found" HTTP body. Overwrite with the real key
#      pulled from the EESSI filesystem-layer Ansible inventory.
#   3. The default server URL list points at Stratum-0 (release-only,
#      not a client endpoint). Replace with the three published
#      Stratum-1s and enable GeoAPI.
#
# Cross-reference: ~/Git/Gitlab/obsidian-notes/Software/HPC/
#   cvmfsexec_arch_linux_eessi_mount_debug.org contains the full debug
#   narrative. This script is the distilled idempotent form.
#
# Env vars:
#   CVMFSEXEC_DIR   where to clone/build cvmfsexec (default: ~/cvmfsexec)
#   EL9_FUSE3_URL   override the el9 fuse3-libs rpm URL if AlmaLinux
#                   restructures their mirror
#   SKIP_CLONE      set to 1 to skip the initial git clone
set -euo pipefail

: "${CVMFSEXEC_DIR:=$HOME/cvmfsexec}"
: "${EL9_FUSE3_URL:=https://repo.almalinux.org/almalinux/9/AppStream/x86_64/os/Packages/fuse3-libs-3.10.2-9.el9.x86_64.rpm}"

msg() { printf '\n== %s ==\n' "$*"; }

# -------- 1. clone cvmfsexec if needed --------
if [ -z "${SKIP_CLONE:-}" ] && [ ! -d "$CVMFSEXEC_DIR/.git" ]; then
    msg "clone cvmfsexec into $CVMFSEXEC_DIR"
    git clone https://github.com/cvmfs/cvmfsexec.git "$CVMFSEXEC_DIR"
fi
[ -d "$CVMFSEXEC_DIR" ] || { echo "no cvmfsexec at $CVMFSEXEC_DIR" >&2; exit 1; }

# -------- 2. build dist if missing --------
# On Arch, makedist refuses to self-run ("Operating system in /etc/os-release
# not supported"), so we explicitly request rhel9-x86_64.
if [ ! -d "$CVMFSEXEC_DIR/dist" ]; then
    msg "build dist via makedist -m rhel9-x86_64 default"
    ( cd "$CVMFSEXEC_DIR" && ./makedist -m rhel9-x86_64 default )
fi

# -------- 3. el9 fuse3-libs (gotcha #1) --------
if ! ldd "$CVMFSEXEC_DIR/dist/usr/lib64/libcvmfs_fuse3.so" 2>/dev/null \
        | grep -q 'libfuse3.so.3 =>.*dist/usr/lib64'; then
    msg "inject el9 libfuse3.so.3 into cvmfsexec dist"
    tmp="$(mktemp -d)"
    trap "rm -rf '$tmp'" RETURN
    curl -sLo "$tmp/fuse3-libs.rpm" "$EL9_FUSE3_URL"
    rm -f "$CVMFSEXEC_DIR/dist/usr/lib64/libfuse3.so.3" \
          "$CVMFSEXEC_DIR/dist/usr/lib64/libfuse3.so.4"
    ( cd "$CVMFSEXEC_DIR/dist" && rpm2cpio "$tmp/fuse3-libs.rpm" \
        | cpio -idmv './usr/lib64/libfuse3.so.3*' >/dev/null )
fi

# -------- 4. real EESSI public key (gotcha #2) --------
key_path="$CVMFSEXEC_DIR/dist/etc/cvmfs/keys/eessi.io/software.eessi.io.pub"
mkdir -p "$(dirname "$key_path")"
if [ ! -f "$key_path" ] || grep -q '404' "$key_path"; then
    msg "installing real EESSI domain key"
    cat > "$key_path" <<'EOF'
-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAyau1UFUcoiqpE5U9StON
W0Trc3PM02AA5kYgknrqZJdusj5PcNg7rhOnrd+SX8BIiVtVMr6mqORXsJ2FNydJ
lfm512GcmurM154m6Hz4I+UttcpVLe1CvlyxjjCrN0siSiPnLDONy3Ih1PWyRlA/
sobSaIhx3Vyn1IzC0nbjstKObAYJs2kjokS+cipX2oIXJSoxkhvXcxmiMCi2GQIs
KTQDT+bATs9eK+ZqY4n5x8VX87AlMBQuSCP5mA8VQPx4aCf8AjHWAn3qmPrhk3od
Z/Cl9vrYzoWJT1HOyumv7aEv7UlY81++3w/AwYKXLJI6ioop2AotjrUm3w2U3+k7
WQIDAQAB
-----END PUBLIC KEY-----
EOF
    cp "$key_path" "$CVMFSEXEC_DIR/dist/etc/cvmfs/keys/eessi.io/eessi.io.pub"
fi

# -------- 5. real Stratum-1 pool (gotcha #3) --------
conf="$CVMFSEXEC_DIR/dist/etc/cvmfs/config.d/software.eessi.io.conf"
mkdir -p "$(dirname "$conf")"
if [ ! -f "$conf" ] || grep -q 'stratum-zero\.eessi' "$conf"; then
    msg "installing correct Stratum-1 URL list"
    cat > "$conf" <<'EOF'
CVMFS_SERVER_URL="http://aws-eu-central-s1.eessi.science/cvmfs/@fqrn@;http://azure-us-east-s1.eessi.science/cvmfs/@fqrn@;http://ral-uk-s1.eessi.science:8000/cvmfs/@fqrn@"
CVMFS_USE_GEOAPI=yes
CVMFS_PUBLIC_KEY=/etc/cvmfs/keys/eessi.io/software.eessi.io.pub
CVMFS_HTTP_PROXY=DIRECT
EOF
fi

# -------- 6. smoke test --------
msg "smoke test: cvmfsexec -N software.eessi.io -- ls /cvmfs/software.eessi.io"
"$CVMFSEXEC_DIR/cvmfsexec" -N software.eessi.io -- bash -c '
    ls /cvmfs/software.eessi.io/versions/ | head &&
    . /cvmfs/software.eessi.io/versions/2025.06/init/bash 2>&1 | tail -3
'

msg "done. add to your shell profile:"
echo "    alias eessi=\"$CVMFSEXEC_DIR/cvmfsexec -N software.eessi.io -- bash -l\""
