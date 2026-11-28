"""Run the pinned passive ETF benchmark through the isolated native entry."""

from __future__ import annotations

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scope", "source", "policy", "contract", "official-source-root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("scope-sha256", "policy-sha256", "contract-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    software = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(software / "src"), str(software)]
    from scripts.run_personal_worker import isolate_environment, require

    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "PERSONAL_ETF_LIVE_ENV_FALSE",
    )
    require(
        args.scope.is_absolute()
        and args.scope.is_file()
        and all(not path.is_symlink() for path in (args.scope, *args.scope.parents)),
        "PERSONAL_ETF_SCOPE_PATH",
    )
    scope_path = args.scope
    require(
        sha256(scope_path.read_bytes()).hexdigest() == args.scope_sha256, "PERSONAL_ETF_SCOPE_PIN"
    )
    raw_scope = scope_path.read_bytes()
    require(len(raw_scope) <= 16 * 1024 * 1024, "PERSONAL_ETF_SCOPE_SIZE")
    descriptor = json.loads(raw_scope)
    require(
        type(descriptor) is dict
        and set(descriptor)
        == {"schema_version", "runtime_root", "read_only_roots", "protected_roots"}
        and descriptor["schema_version"] == "qtrade.personal-etf-benchmark-scope.v1",
        "PERSONAL_ETF_SCOPE_FIELDS",
    )
    isolate_environment(descriptor, software)
    from qtrade.research.personal.contract import digest
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal_etf_benchmark import NAMESPACE, run_benchmark
    from qtrade.research.qlib_core.contract import read_json, write_once

    scope = StorageScope(
        Path(descriptor["runtime_root"]),
        tuple(Path(path) for path in descriptor["read_only_roots"]),
        tuple(Path(path) for path in descriptor["protected_roots"]),
    )
    source = scope.input_path(args.source)
    policy = scope.input_path(args.policy)
    contract_path = scope.input_path(args.contract)
    official_root = scope.input_path(args.official_source_root)
    for path, expected in ((policy, args.policy_sha256), (contract_path, args.contract_sha256)):
        require(sha256(path.read_bytes()).hexdigest() == expected, "PERSONAL_ETF_DOCUMENT_PIN")
    contract = read_json(contract_path)
    require(contract["policy_freeze_sha256"] == args.policy_sha256, "PERSONAL_ETF_FROZEN_POLICY")
    output = scope.destination(args.output, fresh=True)
    result = run_benchmark(
        contract=contract,
        source_path=source,
        policy_path=policy,
        official_source_root=official_root,
        output=output,
        record=True,
    )
    for path, expected in ((policy, args.policy_sha256), (contract_path, args.contract_sha256)):
        require(sha256(path.read_bytes()).hexdigest() == expected, "PERSONAL_ETF_DOCUMENT_CHANGED")
    recording = read_json(output / "recording.json")
    require(
        recording["native_recorder_roundtrip_verified"] is True
        and recording["namespace"] == NAMESPACE
        and bool(recording["artifact_sha256"]),
        "PERSONAL_ETF_RECORDER_REQUIRED",
    )
    for relative, expected in recording["artifact_sha256"].items():
        for path in (
            output / relative,
            output / "readback" / relative,
            output / "artifacts" / recording["recorder_id"] / "artifacts" / relative,
        ):
            require(
                sha256(scope.input_path(path).read_bytes()).hexdigest() == expected,
                "PERSONAL_ETF_RECORDER_BYTES",
            )
    accepted = {
        **result,
        "namespace": NAMESPACE,
        "purpose": contract["purpose"],
        "diagnostic_only": True,
        "scenario_only": True,
        "profit_or_alpha_certified": False,
        "contract_sha256": args.contract_sha256,
        "policy_sha256": args.policy_sha256,
        "source_sha256": contract["source_sha256"],
        "entry_source_sha256": {
            "scripts/run_personal_etf_benchmark.py": sha256(Path(__file__).read_bytes()).hexdigest()
        },
        "recorder": recording,
    }
    accepted["result_id"] = digest(accepted)
    write_once(output / "acceptance.json", accepted)
    print(
        json.dumps(
            {
                key: accepted[key]
                for key in (
                    "result_id",
                    "contract_id",
                    "state",
                    "model_fit_count",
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
