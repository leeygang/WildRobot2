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

        if "--usbmon" in sys.argv:
            from wr2.tools.standing_usb import record

            sys.argv.remove("--usbmon")
            session = Path(sys.argv[sys.argv.index("--session") + 1])
            with record(session):
                return qualify_delivery.main(setup_stand=True)
        return qualify_delivery.main(setup_stand=True)

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Support WR2 before starting. Type SETUP. At READY use f/F or b/B "
        "for 3/5 units, or s to save once the pose is steady. "
        "Use q to cancel. Press Enter after each key.",
    )
    parser.add_argument("--host", default="wrdev.local")
    parser.add_argument("--bundle", type=Path, default=qualify_runtime.DEFAULT_BUNDLE)
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview locally without SSH"
    )
    parser.add_argument("--diagnose-timing", action="store_true")
    parser.add_argument(
        "--usbmon", action="store_true",
        help="Record right-leg USB transfer metadata on the Pi during standing setup",
    )
    args = parser.parse_args()
    try:
        return qualify_runtime.run(
            args.host,
            args.bundle,
            setup_stand=True,
            dry_run=args.dry_run,
            diagnose_timing=args.diagnose_timing,
            usbmon=args.usbmon,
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
