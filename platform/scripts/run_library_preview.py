"""Serve authenticated frozen results on loopback until explicitly stopped."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from qtrade.api.library_preview import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-root", type=Path, required=True)
    args = parser.parse_args()
    static_root = args.static_root.resolve(strict=True)
    if not (static_root / "index.html").is_file():
        parser.error("--static-root must contain the built index.html")
    uvicorn.run(
        create_app(static_root=static_root),
        host="127.0.0.1",
        port=8112,
        access_log=False,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
