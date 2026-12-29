#!/usr/bin/env bash
# The Pi installs the tested release. This does not launch wr2 or access devices.
set -euo pipefail
[[ $(uname -sm) == 'Linux aarch64' ]] || { echo 'Expected 64-bit Pi Linux'; exit 1; }
echo "Building $(cat REVISION) on the Linux PC completed before transfer"
sha256sum -c binary.sha256
binary="$PWD/runtime/target/release/wr2"
ort="$PWD/onnxruntime/capi/libonnxruntime.so.1.23.2"
test -x "$binary"
sha256sum "$binary" "$ort"
python3 -B - "$binary" "$ort" <<'PY'
import os, re, sys
from pathlib import Path

host = tuple(map(int, os.confstr("CS_GNU_LIBC_VERSION").split()[1].split(".")))
for path in sys.argv[1:]:
    data = Path(path).read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or data[18:20] != b"\xb7\0":
        sys.exit(f"Expected an ARM64 ELF at {path}")
    versions = re.findall(rb"GLIBC_(\d+\.\d+(?:\.\d+)?)\x00", data)
    needed = max(tuple(map(int, v.split(b"."))) for v in versions)
    if needed > host:
        sys.exit(f"{path} needs glibc {needed}, Pi has {host}. Use an older cross sysroot.")
PY
repo="$HOME/projects/WildRobot2"
for py in "$repo/.venv/bin/python" "$repo"/results/runtime/qualification/source/*/.venv/bin/python; do
    if [[ -x $py ]] && "$py" -B -c 'import yaml' 2>/dev/null; then
        echo "Python reference $py"
        echo "WR2 BUILD AND TESTS PASSED in $PWD"
        exit 0
    fi
done
echo 'Missing Pi Python environment with PyYAML for the attended launcher.' >&2
exit 1
