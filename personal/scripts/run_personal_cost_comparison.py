"""Execute one pinned personal zero-fee research request in an isolated process."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scope", "reference", "request", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("scope-sha256", "reference-sha256", "request-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / "src"), str(source)]
    from scripts.run_personal_worker import isolate_environment, require

    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "PERSONAL_COST_LIVE_ENV_FALSE",
    )
    require(
        args.scope.is_absolute()
        and args.scope.is_file()
        and all(not path.is_symlink() for path in (args.scope, *args.scope.parents)),
        "PERSONAL_COST_SCOPE_PATH",
    )
    raw_scope = args.scope.read_bytes()
    require(
        len(raw_scope) <= 16 * 1024 * 1024 and sha256(raw_scope).hexdigest() == args.scope_sha256,
        "PERSONAL_COST_SCOPE_PIN",
    )
    value = json.loads(raw_scope)
    require(
        type(value) is dict
        and set(value) == {"schema_version", "runtime_root", "read_only_roots", "protected_roots"}
        and value["schema_version"] == "qtrade.personal-cost-comparison-scope.v1",
        "PERSONAL_COST_SCOPE_FIELDS",
    )
    isolate_environment(value, source)
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal_cost_comparison import run_cost_comparison
    from qtrade.research.qlib_core.contract import read_json

    scope = StorageScope(
        Path(value["runtime_root"]),
        tuple(Path(p) for p in value["read_only_roots"]),
        tuple(Path(p) for p in value["protected_roots"]),
    )
    documents = [
        (scope.input_path(args.reference), args.reference_sha256),
        (scope.input_path(args.request), args.request_sha256),
    ]
    for document, expected in documents:
        require(sha256(document.read_bytes()).hexdigest() == expected, "PERSONAL_COST_INPUT_PIN")

    def phase(name: str) -> None:
        print(json.dumps(dict(phase=name, observed_at=datetime.now(UTC).isoformat())), flush=True)

    result = run_cost_comparison(
        read_json(documents[1][0]), read_json(documents[0][0]), args.output, scope, on_phase=phase
    )
    for document, expected in documents:
        require(
            sha256(document.read_bytes()).hexdigest() == expected, "PERSONAL_COST_INPUT_CHANGED"
        )
    print(
        json.dumps(
            {
                name: result[name]
                for name in [
                    "result_id",
                    "parent_result_id",
                    "prediction_sha256",
                    "model_fit_count",
                    "segments",
                    "personal_economic_admission",
                    "paper_admission",
                    "live_trading_enabled",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
