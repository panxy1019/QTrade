"""Reconcile a generated H10 parquet against independent frozen real quote and cash cases."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


LABEL_STATES = {"RAW_PRICE_AND_FEES_OBSERVED", "RAW_PRICE_FEES_AND_CASH_OBSERVED"}
CASH_STATES = {"KNOWN_UNAFFORDABLE_PREOPEN", "KNOWN_ENTRY_SUSPENDED", "KNOWN_ENTRY_BUY_LIMIT",
               "KNOWN_ENTRY_GAP", "KNOWN_ENTRY_CAPACITY_OR_CASH"}
SOURCE_SAMPLE_SHA = "9fbae510b93a532739011df7cbe9d5b22ad60ee32e82869bae13cc7f13240e9f"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify_schema(table, receipt):
    state = table["state"].astype("object")
    require(table.index.names == ["datetime", "instrument"] and table.index.is_unique and
            table.index.is_monotonic_increasing, "Published scoring index malformed")
    require(len(table) == receipt["score_rows"], "Scoring-row count differs from producer receipt")
    require(Counter(state) == receipt["coverage"]["whole_window_before_fold_specific_purge"]["state_counts"],
            "Parquet statuses differ from receipt")
    finite = np.isfinite(table["raw_label"].to_numpy())
    cash = state.isin(CASH_STATES)
    trade = state.isin(LABEL_STATES)
    require(np.array_equal(finite, (cash | trade).to_numpy()), "Unresolved state has a label or complete state lacks one")
    require(table.loc[~(cash | trade), "raw_label"].isna().all(), "Unresolved state did not stay null")
    require((table.loc[cash, "raw_label"] == 0).all() and (table.loc[cash, "entry_proxy_raw_shares"] == 0).all()
            and table.loc[cash, "exit_session"].isna().all(), "Cash state contains a stock trade")
    require((table.loc[trade, "entry_proxy_raw_shares"] >= 100).all() and
            (table.loc[trade, "entry_proxy_raw_shares"] <= table.loc[trade, "planned_raw_shares"]).all() and
            (table.loc[trade, "entry_proxy_raw_shares"] % 100 == 0).all(), "Label entry violates RAW lot")
    for key in ("label_endpoint", "planned_exit_session", "exit_session"):
        require(table.loc[trade, key].notna().all(), f"Trade has no {key}")
    require(table.loc[cash, "label_endpoint"].notna().all() and
            table.loc[cash | trade, "label_endpoint"].equals(table.loc[cash | trade, "planned_exit_session"]),
            "Finite labels disagree with their common H10 clock")
    require(table.loc[trade, "exit_session"].equals(table.loc[trade, "planned_exit_session"]),
            "A completed position exited outside nominal H10")
    paid = state == "RAW_PRICE_FEES_AND_CASH_OBSERVED"
    require((table.loc[paid, "net_cash_entitlement_cny"] >= 0).all() and
            (table.loc[~paid & finite, "net_cash_entitlement_cny"] == 0).all(), "Cash records do not reconcile with state")
    return {"finite_labels": int(finite.sum()), "zero_cash": int(cash.sum()), "complete_trades": int(trade.sum()),
            "with_paid_cash_dividend": int(paid.sum()), "unknown": int((~finite).sum()),
            "historical_known_at": int(table["label_available_at"].notna().sum()),
            "recorded_capture_at": int(table["source_observed_at"].notna().sum())}


def compare_samples(table, sample, reviewed):
    counts = Counter()
    differences = []
    net_rights = Decimal(0)
    for row in sample["rows"]:
        key = pd.Timestamp(row["date"]), row["code"]
        if key not in table.index:
            continue
        counts["source_sample_matched_keys"] += 1
        got = table.loc[key]
        if row["strict_date_research_label"]:
            if (math.isclose(got.raw_label, row["h10_net_reference_return"], rel_tol=0, abs_tol=1e-12)
                    and got.entry_proxy_raw_shares == row["qty_entry_proxy"]):
                counts["source_sample_full_cash_value_equal"] += 1
            else:
                differences.append(["direct_raw", row["date"], row["code"], row["status"], str(got.state)])
        elif row["status"] == "UNAFFORDABLE_PREOPEN":
            if got.raw_label == 0 and got.state == "KNOWN_UNAFFORDABLE_PREOPEN":
                counts["source_sample_confirmed_zero_equal"] += 1
            else:
                differences.append(["direct_cash", row["date"], row["code"], row["status"], str(got.state)])
        elif row["status"] == "FACTOR_TRANSITION_MISSING_EVENT_REFERENCE":
            if pd.isna(got.raw_label) and got.state == "ACTION_EVIDENCE_REQUIRED":
                counts["source_sample_unknown_equal"] += 1
            else:
                differences.append(["direct_action", row["date"], row["code"], row["status"], str(got.state)])
    for row in reviewed["rows"]:
        key = pd.Timestamp(row["signal_session"]), row["instrument"]
        if key not in table.index:
            continue
        counts["expanded_review_matched_keys"] += 1
        got = table.loc[key]
        label = float(row["label"])
        rights = sum((Decimal(credit["cash_net_cny"]) for credit in row.get("cash_entitlements", [])), Decimal(0))
        equal_value = math.isclose(got.raw_label, label, rel_tol=0, abs_tol=1e-12)
        if row["state"] == "RAW_PRICE_AND_FEES_OBSERVED":
            if equal_value and got.entry_proxy_raw_shares == row["shares"] and got.label_endpoint == pd.Timestamp(row["endpoint"]) and math.isclose(
                    got.net_cash_entitlement_cny, float(rights), rel_tol=0, abs_tol=1e-12):
                counts["expanded_review_full_trade_equal"] += 1
                if rights > 0:
                    counts["expanded_review_matched_entitled_trades"] += 1
                    net_rights += rights
            else:
                differences.append(["expanded_trade", row["signal_session"], row["instrument"], row["state"], str(got.state)])
        elif equal_value and got.state in CASH_STATES and got.label_endpoint == got.planned_exit_session:
            counts["expanded_review_zero_cash_equal_with_conservative_h10_endpoint"] += 1
        else:
            differences.append(["expanded_cash", row["signal_session"], row["instrument"], row["state"], str(got.state)])
    return {"counts": dict(counts), "matched_net_cash_rights_cny": str(net_rights), "differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("generated-root", "raw-sample", "expanded-review", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    root = args.generated_root
    labels = root / "labels.parquet"
    receipt = json.loads((root / "result.json").read_bytes())
    require(sha(labels) == receipt["labels_sha256"], "Output parquet hash differs")
    require(sha(args.raw_sample) == SOURCE_SAMPLE_SHA, "Previous 64 direct market sample changed")
    sample = json.loads(args.raw_sample.read_bytes())
    review = json.loads(args.expanded_review.read_bytes())
    require(review["sample_rows"] == 165 and review["action_bundles"]["actions_sha256"] == receipt["action_bundle_sha256"],
            "Previous expanded review identity differs")
    table = pd.read_parquet(labels)
    controls = verify_schema(table, receipt)
    comparisons = compare_samples(table, sample, review)
    same_scope = receipt["scope"] == "FULL_SCORE_INDEX"
    counts = comparisons["counts"]
    require(not same_scope or (counts["source_sample_matched_keys"] == 64 and
                               counts["expanded_review_matched_keys"] == 165), "Full output lost frozen sample keys")
    report = {"scope": receipt["scope"], "input_sha256": {str(x): sha(x) for x in (
        labels, root / "result.json", args.raw_sample, args.expanded_review)}, "state_checks": controls,
        "comparison": comparisons}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"scope": receipt["scope"], **controls, **comparisons}, ensure_ascii=False))
    if comparisons["differences"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
