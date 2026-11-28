"""Read-only API dependency/path/hash probe; no credentials or service startup."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from typing import Any


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    result: dict[str, Any] = {
        "schema_version": "qtrade.research-resume-api-probe.v1",
        "state": "FAILED", "live_trading_enabled": False,
        "credentials_read": False, "service_started": False, "worker_started": False,
    }
    try:
        if not sys.dont_write_bytecode:
            raise ValueError("RUN_WITH_BYTECODE_DISABLED")
        if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false":
            raise ValueError("LIVE_DISABLED_REQUIRED")
        source = args.source_root
        if (not source.is_absolute() or not source.is_dir()
                or any(item.is_symlink() for item in (source, *source.parents))):
            raise ValueError("PLAIN_ABSOLUTE_SOURCE_REQUIRED")
        source = source.resolve()
        sys.path[:0] = [str(source / "src"), str(source)]
        importlib.invalidate_caches()
        executable = Path(sys.executable).resolve(strict=True)
        result.update(python=sys.version, executable=str(executable),
                      executable_sha256=file_hash(executable), source_root=str(source))
        modules: dict[str, Any] = {}
        result["modules"] = modules
        for name in ("fastapi", "uvicorn", "pyarrow", "qtrade",
                     "qtrade.api.general_research_local", "qtrade.research.general_research_jobs",
                     "qtrade.research.general_research_analysis"):
            loaded = importlib.import_module(name)
            location = loaded.__file__
            if location is None:
                raise ValueError("MODULE_FILE_REQUIRED")
            path = Path(location).resolve(strict=True)
            if name.startswith("qtrade") and not path.is_relative_to(source / "src"):
                raise ValueError("QTRADE_IMPORT_OUTSIDE_PINNED_SOURCE")
            modules[name] = {"path": str(path), "sha256": file_hash(path)}
            if name in {"fastapi", "uvicorn", "pyarrow"}:
                modules[name]["version"] = importlib.metadata.version(name)
        result["state"] = "PASSED_IMPORTS_ONLY"
    except Exception as error:
        # Only exception type is public. Exception text may contain private data.
        result["error_type"] = type(error).__name__
    print(json.dumps(result, sort_keys=True))
    return 0 if result["state"] == "PASSED_IMPORTS_ONLY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
