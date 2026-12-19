"""The `cm` command."""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cm", description="CAMELYON MIL pipeline")
    ap.add_subparsers(dest="cmd", required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
