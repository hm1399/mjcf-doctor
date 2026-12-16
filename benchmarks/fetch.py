"""Manifest-driven sparse-checkout fetcher for external robot benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BENCHMARKS_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = BENCHMARKS_ROOT / "manifest.json"
DOWNLOADS_DIR = BENCHMARKS_ROOT / "downloads"


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("benchmarks", []))


def _run_git(args: Sequence[str], cwd: Path | None = None) -> None:
    cmd = ["git", *args]
    res = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"git command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr.strip()}"
        )


def fetch_entry(entry: dict[str, Any], downloads_dir: Path = DOWNLOADS_DIR) -> Path:
    """Idempotently fetch one benchmark entry via shallow sparse-checkout."""
    downloads_dir.mkdir(parents=True, exist_ok=True)
    entrypoint = downloads_dir / str(entry["entrypoint"])
    repo_dir = downloads_dir / str(entry["dest"])
    revision = str(entry["revision"])
    sparse_paths = list(entry["sparse_paths"])
    if not (repo_dir / ".git").is_dir():
        _run_git(
            [
                "clone",
                "--no-checkout",
                "--filter=blob:none",
                "--depth",
                "1",
                "--sparse",
                str(entry["repo"]),
                str(repo_dir),
            ]
        )
        _run_git(["fetch", "--depth", "1", "--filter=blob:none", "origin", revision], cwd=repo_dir)
        _run_git(["sparse-checkout", "set", *sparse_paths], cwd=repo_dir)
        _run_git(["checkout", "--detach", revision], cwd=repo_dir)
    else:
        current = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
        ).strip()
        if current != revision:
            raise RuntimeError(
                f"{repo_dir} contains {current}, expected {revision}. Move the existing checkout aside before fetching."
            )
        if not entrypoint.is_file():
            _run_git(["sparse-checkout", "add", *sparse_paths], cwd=repo_dir)

    if not entrypoint.is_file():
        raise FileNotFoundError(
            f"Fetched benchmark '{entry['id']}' but expected entrypoint is missing: {entrypoint}"
        )
    if hashlib.sha256(entrypoint.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Unexpected model content in {entrypoint}")
    return entrypoint


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/fetch.py",
        description="Fetch curated external robot benchmarks into gitignored benchmarks/downloads/.",
    )
    parser.add_argument("--list", action="store_true", help="List available benchmarks and status.")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="ID",
        help="Fetch only the specified benchmark ID(s).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Fetch all benchmarks listed in benchmarks/manifest.json.",
    )
    args = parser.parse_args(argv)
    entries = load_manifest()

    if args.list or (not args.only and not args.all):
        for e in entries:
            ep = DOWNLOADS_DIR / str(e["entrypoint"])
            status = "PRESENT" if ep.is_file() else "missing"
            print(
                f"  [{status:7s}] {e['id']:16s} (Tier {e['tier']}, {e['format']:4s}) - {e['notes']}"
            )
        return 0

    by_id = {str(e["id"]): e for e in entries}
    if args.only:
        unknown = [bid for bid in args.only if bid not in by_id]
        if unknown:
            print(f"Unknown benchmark ID(s): {unknown}. Valid: {sorted(by_id)}", file=sys.stderr)
            return 2
        selected = [by_id[bid] for bid in args.only]
    else:
        selected = entries

    for entry in selected:
        bid = str(entry["id"])
        print(f"Fetching {bid} ...")
        ep = fetch_entry(entry)
        print(f"  OK -> {ep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
