"""Tune the harness-supported standing pose from an attended Mac terminal."""

import argparse
from pathlib import Path
import subprocess
import sys

from wr2.tools import qualify_runtime


def main():
    if "--session" in sys.argv:
        # The pinned Pi checkout runs the same interlocks, bus owners and cleanup.
        from wr2.tools import qualify_delivery

        return qualify_delivery.main(setup_stand=True)

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Support WR2 before starting. Type SETUP. At READY use f/F or b/B "
        "for 3/5 units, or s to save. At CORRECT use the displayed keys to reduce tilt. "
        "Use q to cancel. Press Enter after each key.",
    )
    parser.add_argument("--host", default="wrdev.local")
    parser.add_argument("--bundle", type=Path, default=qualify_runtime.DEFAULT_BUNDLE)
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview locally without SSH"
    )
    parser.add_argument("--diagnose-timing", action="store_true")
    args = parser.parse_args()
    try:
        return qualify_runtime.run(
            args.host,
            args.bundle,
            setup_stand=True,
            dry_run=args.dry_run,
            diagnose_timing=args.diagnose_timing,
        )
    except (
        RuntimeError,
        OSError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        parser.exit(1, f"Standing setup failed. {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
