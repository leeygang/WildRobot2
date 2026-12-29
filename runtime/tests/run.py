"""Build the Rust unit tests with Cargo and run them at a stable path."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    toolchain = root / "build/rust/toolchain/bin"
    if not shutil.which("cargo") and (toolchain / "cargo").is_file():
        os.environ["PATH"] = str(toolchain) + os.pathsep + os.environ["PATH"]
        os.environ.setdefault("CARGO_HOME", str(root / "build/rust/cargo"))
    result = subprocess.run(
        [
            "cargo", "test", "--locked", "--manifest-path", "runtime/Cargo.toml",
            "--target", "host-tuple", "--profile", "dev", "--bin", "wr2",
            "--no-run", "--message-format=json-render-diagnostics",
        ],
        cwd=root, check=True, text=True, stdout=subprocess.PIPE,
    )
    # Cargo owns the hashed path. Use its artifact record, never a glob
    # that might select a stale executable from a different build.
    (source,) = (
        Path(item["executable"])
        for item in map(json.loads, result.stdout.splitlines())
        if item.get("executable") and item["profile"]["test"]
        and item["target"]["name"] == "wr2"
    )
    binary = root / "runtime/target/wr2-tests"
    if not binary.exists() or source.read_bytes() != binary.read_bytes():
        shutil.copy(source, binary)
    print(f"Running {binary}", flush=True)
    return subprocess.run([binary, *sys.argv[1:]], cwd=root / "runtime").returncode


if __name__ == "__main__":
    raise SystemExit(main())
