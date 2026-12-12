"""Emit the canonical certificate or replay it against an exact byte stream."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact_holonomy.algebra import certify_algebra
from exact_holonomy.polytopes import certify_polytopes
from exact_holonomy.transport import certify_transport


def certificate():
    report = {"algebra": certify_algebra(), "transport": certify_transport(),
              "codes": certify_polytopes(), "schema": "holosphere.exact.v1"}
    return (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="require the complete, canonical certificate")
    args = parser.parse_args()
    try:
        actual = certificate()
        if args.check is not None and args.check.read_bytes() != actual:
            raise ValueError("certificate mismatch")
    except (ValueError, OSError) as error:
        print(json.dumps({"verified": False, "reason": str(error)}), file=sys.stderr)
        return 1
    sys.stdout.buffer.write(actual)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
