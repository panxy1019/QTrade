"""Compare three source-bound native paths using exact operator-pinned artifacts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scope", "pins", "parent", "zero", "benchmark", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("scope-sha256", "pins-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    software = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(software / "src"), str(software)]
    from scripts.run_personal_worker import isolate_environment, require

    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "PERSONAL_PATH_COMPARISON_LIVE_FALSE",
    )
    require(
        args.scope.is_absolute()
        and args.scope.is_file()
        and all(not path.is_symlink() for path in (args.scope, *args.scope.parents)),
        "PERSONAL_PATH_COMPARISON_SCOPE_PATH",
    )
    scope_path = args.scope
    require(
        sha256(scope_path.read_bytes()).hexdigest() == args.scope_sha256,
        "PERSONAL_PATH_COMPARISON_SCOPE_PIN",
    )
    raw_scope = scope_path.read_bytes()
    require(len(raw_scope) <= 16 * 1024 * 1024, "PERSONAL_PATH_COMPARISON_SCOPE_SIZE")
    descriptor = json.loads(raw_scope)
    require(
        type(descriptor) is dict
        and set(descriptor)
        == {"schema_version", "runtime_root", "read_only_roots", "protected_roots"}
        and descriptor["schema_version"] == "qtrade.personal-path-comparison-scope.v1",
        "PERSONAL_PATH_COMPARISON_SCOPE_FIELDS",
    )
    isolate_environment(descriptor, software)
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal_native_comparison import compare_paths
    from qtrade.research.qlib_core.contract import read_json

    scope = StorageScope(
        Path(descriptor["runtime_root"]),
        tuple(Path(path) for path in descriptor["read_only_roots"]),
        tuple(Path(path) for path in descriptor["protected_roots"]),
    )
    pins = scope.input_path(args.pins)
    require(
        sha256(pins.read_bytes()).hexdigest() == args.pins_sha256,
        "PERSONAL_PATH_COMPARISON_INPUT_PIN",
    )
    result = compare_paths(
        scope.input_path(args.parent),
        scope.input_path(args.zero),
        scope.input_path(args.benchmark),
        scope.destination(args.output, fresh=True),
        expected_pins=read_json(pins),
    )
    require(
        sha256(pins.read_bytes()).hexdigest() == args.pins_sha256,
        "PERSONAL_PATH_COMPARISON_INPUT_CHANGED",
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "comparison_id",
                    "state",
                    "initial_cash_cny",
                    "segments",
                    "paper_admission",
                    "live_trading_enabled",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
