#!/usr/bin/env python3
"""Check, or with --write update, every file that repeats the release version.

The version itself is the VERSION line in scripts/release.sh.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "scripts/release.sh"
# Each pattern captures the text before the version, then the version itself.
COPIES = {
    "pyproject.toml": ("pyproject.toml", r'(\A\[project\]\n(?:(?!\[).*\n)*?version = ")([^"]+)'),
    "uv.lock": ("uv.lock", r'(^name = "engrai-server"\nversion = ")([^"]+)'),
    "ui/package.json": ("ui/package.json", r'(\A\{\n(?:  ".*\n)*?  "version": ")([^"]+)'),
    "ui/package-lock.json": ("ui/package-lock.json", r'(\A\{\n(?:  ".*\n)*?  "version": ")([^"]+)'),
    "ui/package-lock.json (root package)": (
        "ui/package-lock.json",
        r'(^    "": \{\n(?:      ".*\n)*?      "version": ")([^"]+)',
    ),
    "Containerfile OCI_VERSION": ("Containerfile", r"(^ARG OCI_VERSION=)(\S+)"),
    "COPR RPM spec": (".copr/engrai-server.spec", r"(^Version:\s+)(\S+)"),
}


def release_version(root: Path = ROOT) -> str:
    match = re.search(r"^VERSION=(.*)$", (root / SOURCE).read_text(), re.M)
    version = match.group(1).strip() if match else ""
    if not re.fullmatch(r"(0|[1-9]\d*)(\.(0|[1-9]\d*)){2}", version):
        raise ValueError(f"{SOURCE}: VERSION must look like 1.2.3, got {version!r}")
    return version


def check_version(root: Path = ROOT, write: bool = False) -> str:
    expected = release_version(root)
    errors = []
    for name, (path, pattern) in COPIES.items():
        file = root / path
        text = file.read_text()
        match = re.search(pattern, text, re.M)
        if match is None:
            errors.append(f"{name}: version entry not found")
        elif match.group(2) != expected:
            if write:
                file.write_text(text[: match.start(2)] + expected + text[match.end(2) :])
            else:
                errors.append(f"{name}: {match.group(2)!r}, expected {expected!r}")
    if errors:
        raise ValueError("Version mismatch (run ./scripts/release.sh):\n" + "\n".join(errors))
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Copy VERSION into every file")
    args = parser.parse_args()
    try:
        print(check_version(write=args.write))
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
