"""One fixed Alpha158 fit, both no-refit proofs, then original-cost valid portfolio.

Run under an external time/RSS process-group supervisor. Paths are explicit;
there is no ACTIVE/model discovery, parameter search or account operation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import qlib_alpha158_cszscore as model
from qtrade.research import qlib_alpha158_cszscore_portfolio as portfolio
from qtrade.research.data_versions import file_hash
from scripts.atomic_json import write_json_immutable

FIT_BUDGETS = {"feature_cells": 64 * 100 * 158, "feature_bytes": 64 * 1024**2,
               "max_peak_rss_bytes": 2 * 1024**3, "total_seconds": 300,
               "output_bytes": 128 * 1024**2, "minimum_free_bytes": 512 * 1024**2}
PORTFOLIO_BUDGETS = {"score_rows": 1600, "score_bytes": 8 * 1024**2,
                     "quote_cells": 16 * 100 * 12, "quote_bytes": 64 * 1024**2,
                     "max_peak_rss_bytes": 2 * 1024**3, "total_seconds": 300,
                     "output_bytes": 512 * 1024**2, "minimum_free_bytes": 512 * 1024**2}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("version-root", "data-database", "baseline-root", "reference-definition",
                 "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    daily._disabled()
    reference = json.loads(args.reference_definition.read_bytes())
    model.require(reference.get("evidence_sha256") == portfolio.ORIGINAL_REFERENCE_SHA256,
                  "ORIGINAL_REFERENCE_SETTINGS_REQUIRED")
    root = archive._isolated_output(args.output_root, (
        Path(__file__).resolve().parents[1], args.version_root, args.data_database,
        args.baseline_root, args.reference_definition))
    before = file_hash(args.reference_definition)
    manifest = model.fit_qlib_model(version_root=args.version_root,
                                    data_database=args.data_database,
                                    baseline_root=args.baseline_root,
                                    budgets=FIT_BUDGETS, output_root=root / "model",
                                    source_revision=args.source_revision)
    spec = archive._read_json(root / "model/specification.json")
    selected = next(row for row in spec["segments"] if row["name"] == "valid")
    result = portfolio.run_signal_portfolio(
        version_root=args.version_root, data_database=args.data_database, registry=None,
        parent_root=root / "model", parent_specification_sha256=manifest["specification_sha256"],
        reference_definition=reference,
        signal_kind=model.KIND, factor_ref=None, common_feature_refs=[],
        decision_range=[selected["start"], selected["end"]], budgets=PORTFOLIO_BUDGETS,
        model_root=root / "model", model_specification_sha256=manifest["specification_sha256"],
        output_root=root / "valid-portfolio", source_revision=args.source_revision,
        execution_context_mode="controlled")
    model.require(file_hash(args.reference_definition) == before, "REFERENCE_CHANGED")
    summary = {"recipe_id": model.RECIPE_ID, "model_experiment_id": manifest["experiment_id"],
               "model_specification_sha256": manifest["specification_sha256"],
               "valid_portfolio_run_id": result["run_id"],
               "valid_portfolio_state": result["state"], "reference_sha256": before,
               "decision_range": [selected["start"], selected["end"]],
               "test_used_for_selection": False, "model_activation": False,
               "paper_admission": False, "live_trading_enabled": False}
    write_json_immutable(root / "round-summary.json", summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
