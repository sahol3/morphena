#!/usr/bin/env python3
"""Create a Morphena control file before running analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv  # noqa: E402
from lib.control import PRESETS, write_control_template  # noqa: E402

maybe_reexec_venv(__file__)


def main() -> int:
    ap = argparse.ArgumentParser(description="Create a Morphena expected-results control file.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="auto", choices=["auto", *sorted(PRESETS)])
    ap.add_argument("--expected-result", default="")
    args = ap.parse_args()

    control = write_control_template(args.out, args.preset, args.expected_result)
    print(f"[init_control] wrote {args.out}")
    print(f"[init_control] preset={control['preset']} primary_task={control['expected_results'].get('primary_task')}")
    print(f"[init_control] routing={control.get('routing', {}).get('source')} suggested={control.get('routing', {}).get('suggested', {}).get('preset')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
