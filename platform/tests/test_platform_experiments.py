"""Read-only view admission, with actual comparison-archive verification."""
# ruff: noqa: F811 -- imported pytest fixtures intentionally match parameters.
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from test_experiment_comparison import (  # noqa: F401
    accepted_archives,
    archive,
    factor_data,
    strategy_data,
)
from test_qlib_workflow import client  # noqa: F401

from qtrade.api import research_platform as api
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import experiment_comparison as comparison
from qtrade.research import platform_experiments as view
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical


@pytest.fixture(autouse=True)
def unconfigured(monkeypatch):
    monkeypatch.delenv(view.PATH_ENV, raising=False)
    monkeypatch.delenv(view.HASH_ENV, raising=False)
    monkeypatch.delenv(view.INDEX_PATH_ENV, raising=False)
    monkeypatch.delenv(view.INDEX_HASH_ENV, raising=False)


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(value) + b"\n")


@pytest.fixture
def rejected(tmp_path):
    root = tmp_path / "failed"
    write(root / "failure.json", signed({**AUTHORITY,
        "state": "FAILED_NO_ACCEPTED_BACKTEST_RESULT", "error_class": "HeldMarkUnavailable",
        "job_id": "a" * 32, "automatic_retry": False}))
    write(root / "rejected-execution-context.json", signed({**AUTHORITY,
        "schema_version": "qtrade.rejected-execution-valuation.v1", "job_id": "a" * 32,
        "context": {"accepted_nav": None, "cash": 28635.48,
                    "unpriced_holdings": ["SH605258"]}}))
    output = tmp_path / "comparison"
    comparison.compare_archives([comparison.ArchiveInput(root)], output=output,
                                source_revision="d" * 40)
    return output


def configure(root, monkeypatch):
    monkeypatch.setenv(view.PATH_ENV, str(root / "comparison.json"))
    monkeypatch.setenv(view.HASH_ENV, file_hash(root / "comparison.json"))


def configure_index(path, roots, monkeypatch, *, default="short"):
    value = {"schema_version": view.INDEX_SCHEMA, "default_id": default,
        "archives": [{"id": identity, "label": f"Archive {identity}",
            "path": str(root / "comparison.json"),
            "sha256": file_hash(root / "comparison.json")} for identity, root in roots]}
    write(path, value)
    monkeypatch.setenv(view.INDEX_PATH_ENV, str(path))
    monkeypatch.setenv(view.INDEX_HASH_ENV, file_hash(path))
    return value


def test_default_is_explicit_unavailable_without_io_or_queue(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unconfigured display must not discover or execute research")
    monkeypatch.setattr(view, "verify_comparison_archive", forbidden)
    result = view.platform_experiments()
    assert result["state"] == "UNAVAILABLE" and result["reason"] == "NOT_CONFIGURED"
    assert result["comparison"] is None
    assert result == signed({key: item for key, item in result.items() if key != "evidence_sha256"})


def test_real_verified_comparison_preserves_rejected_nulls_and_sources(rejected, monkeypatch):
    configure(rejected, monkeypatch)
    before = {path: path.read_bytes() for path in rejected.rglob("*") if path.is_file()}
    result = view.platform_experiments()
    assert result["state"] == "AVAILABLE", result
    row = result["comparison"]["rows"][0]
    assert row["metrics"] is row["ic"] is row["fees_cny"] is row["performance_rank"] is None
    assert row["failure_reason"] == "HeldMarkUnavailable"
    assert row["rejected_execution_context"]["unpriced_holdings"] == ["SH605258"]
    assert row["source"]["source_manifest_present"] is False
    assert row["source"]["inventory_sha256"]
    assert result["comparison"]["comparison_sha256"] == file_hash(rejected / "comparison.json")
    assert str(rejected) not in json.dumps(result)
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert all(result[key] is False for key in (
        "live_trading_enabled", "external_order_transmission", "paper_admission",
        "model_activation"))


def test_real_accepted_archives_keep_exact_groups_ranks_metrics_and_native_source(
    accepted_archives, tmp_path, monkeypatch
):
    output = tmp_path / "accepted-comparison"
    original = comparison.compare_archives([comparison.ArchiveInput(root)
        for root in accepted_archives], output=output, source_revision="d" * 40)
    configure(output, monkeypatch)
    result = view.platform_experiments()
    assert result["state"] == "AVAILABLE", result
    shown = result["comparison"]
    for expected, actual in zip(original["rows"], shown["rows"], strict=True):
        for key in ("metrics", "ic", "fees_cny", "performance_rank", "net_group_id", "ic_group_id"):
            assert actual[key] == expected[key]
    net = next(group for group in shown["groups"] if group["kind"] == "NET_PORTFOLIO")
    assert net["contract"]["portfolio"]["native_flags"]["only_tradable"] is None
    assert net["contract"]["portfolio"]["native_flags_binding"] == (
        "BOUND_ONLY_BY_IDENTICAL_ARCHIVED_NATIVE_CONFIG_SOURCE")
    assert net["contract"]["schedule"]["sessions"] == 5
    assert net["contract_sha256"] == net["group_id"].removeprefix("net-")
    invalid_rank = deepcopy(original)
    invalid_rank["rows"][0]["performance_rank"] = 100
    with pytest.raises(ValueError, match="INVALID"):
        view._project(invalid_rank, view._bounded_inventory(output))
    invalid_metric = deepcopy(original)
    invalid_metric["rows"][0]["metrics"]["total_return_net"] = "NaN"
    with pytest.raises(ValueError, match="INVALID"):
        view._project(invalid_metric, view._bounded_inventory(output))


@pytest.mark.parametrize("case", ["missing_hash", "bad_hash", "wrong_hash", "relative",
                                  "wrong_file"])
def test_explicit_configuration_is_pinned_and_never_guesses(rejected, monkeypatch, case):
    configure(rejected, monkeypatch)
    if case == "missing_hash":
        monkeypatch.delenv(view.HASH_ENV)
    elif case == "bad_hash":
        monkeypatch.setenv(view.HASH_ENV, "not-a-hash")
    elif case == "wrong_hash":
        monkeypatch.setenv(view.HASH_ENV, "0" * 64)
    elif case == "relative":
        monkeypatch.setenv(view.PATH_ENV, "comparison.json")
    else:
        monkeypatch.setenv(view.PATH_ENV, str(rejected / "manifest.json"))
    result = view.platform_experiments()
    assert result["state"] == "UNAVAILABLE" and result["reason"] == "INVALID_SOURCE"
    assert result["comparison"] is None and str(rejected) not in json.dumps(result)


@pytest.mark.parametrize("target", ["comparison.json", "inputs/000.json", "manifest.json"])
def test_tampered_archive_drops_results_instead_of_serving_stale(rejected, monkeypatch, target):
    configure(rejected, monkeypatch)
    assert view.platform_experiments()["state"] == "AVAILABLE"
    (rejected / target).write_bytes(b"{}\n")
    result = view.platform_experiments()
    assert result["state"] == "UNAVAILABLE" and result["comparison"] is None


@pytest.mark.parametrize("bound", ["MAX_COMPARISON_BYTES", "MAX_ARCHIVE_BYTES", "MAX_ARCHIVE_FILES",
                                  "MAX_RESPONSE_BYTES"])
def test_file_archive_and_response_budgets_fail_closed(rejected, monkeypatch, bound):
    configure(rejected, monkeypatch)
    monkeypatch.setattr(view, bound, 1)
    assert view.platform_experiments()["reason"] == "INVALID_SOURCE"


def test_mid_verify_mutation_is_rejected(rejected, monkeypatch):
    configure(rejected, monkeypatch)
    original = view.verify_comparison_archive
    def changed(root):
        value = original(root)
        (root / "inputs/000.json").write_bytes(b"{}")
        return value
    monkeypatch.setattr(view, "verify_comparison_archive", changed)
    assert view.platform_experiments()["reason"] == "INVALID_SOURCE"


def test_rejected_result_cannot_be_projected_as_zero_return(rejected):
    value = deepcopy(comparison.verify_comparison_archive(rejected))
    value["rows"][0]["metrics"] = {key: "0" for key in view.METRICS}
    with pytest.raises(ValueError, match="INVALID"):
        view._project(value, view._bounded_inventory(rejected))


def test_public_endpoint_is_signed_no_store_and_independent_of_catalog_or_auth(
    client, rejected, monkeypatch
):
    http, _ = client
    http.app.include_router(api.router)
    configure(rejected, monkeypatch)
    def forbidden():
        pytest.fail("Reading an existing result must not access component or execution catalog")
    monkeypatch.setattr(api, "_catalog", forbidden)
    response = http.get("/research/platform/experiments")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    result = response.json()
    assert result == view.platform_experiments()
    monkeypatch.setenv(view.HASH_ENV, "0" * 64)
    assert http.get("/research/platform/experiments").json()["comparison"] is None
    assert http.post("/research/platform/experiments", json={}).status_code == 405


def test_index_defaults_and_selects_separate_fully_verified_archives(
    rejected, accepted_archives, tmp_path, monkeypatch
):
    output = tmp_path / "accepted-comparison"
    original = comparison.compare_archives([comparison.ArchiveInput(root)
        for root in accepted_archives], output=output, source_revision="d" * 40)
    index_path = tmp_path / "operator-index.json"
    configure_index(index_path, [("short", rejected), ("long", output)], monkeypatch)
    default = view.platform_experiments()
    assert default["selected_archive_id"] == "short"
    assert default["index_sha256"] == file_hash(index_path)
    assert default["archives"] == [{"id": "short", "label": "Archive short", "available": True},
        {"id": "long", "label": "Archive long", "available": True}]
    selected = view.platform_experiments("long")
    assert selected["comparison"]["comparison_id"] == original["comparison_id"]
    assert selected["comparison"]["rows"] != default["comparison"]["rows"]
    for expected, actual in zip(original["rows"], selected["comparison"]["rows"], strict=True):
        assert actual["performance_rank"] == expected["performance_rank"]
        assert actual["net_group_id"] == expected["net_group_id"]
    assert str(tmp_path) not in json.dumps(selected)
    assert all("path" not in entry and "sha256" not in entry for entry in selected["archives"])
    assert selected == signed({key: item for key, item in selected.items()
                               if key != "evidence_sha256"})


def test_bad_archive_is_unavailable_without_poisoning_other_entries(
    rejected, tmp_path, monkeypatch
):
    missing = tmp_path / "missing"
    index_path = tmp_path / "operator-index.json"
    document = configure_index(index_path, [("short", rejected)], monkeypatch)
    document["archives"].append({"id": "broken", "label": "Broken archive",
        "path": str(missing / "comparison.json"), "sha256": "0" * 64})
    write(index_path, document)
    monkeypatch.setenv(view.INDEX_HASH_ENV, file_hash(index_path))
    result = view.platform_experiments()
    assert result["state"] == "AVAILABLE"
    assert result["archives"][1]["available"] is False
    selected = view.platform_experiments("broken")
    assert selected["state"] == "UNAVAILABLE" and selected["reason"] == "INVALID_SOURCE"
    assert selected["comparison"] is None and selected["selected_archive_id"] == "broken"
    assert selected["archives"][0]["available"] is True
    assert str(tmp_path) not in json.dumps(selected)


@pytest.mark.parametrize("case", ["missing_hash", "wrong_hash", "relative", "duplicate_key",
    "duplicate_id", "extra_key", "unknown_default", "empty", "too_many", "oversized",
    "invalid_id", "invalid_label", "relative_archive", "wrong_archive_file"])
def test_invalid_index_fails_closed_without_single_archive_fallback(
    rejected, tmp_path, monkeypatch, case
):
    configure(rejected, monkeypatch)
    path = tmp_path / "operator-index.json"
    document = configure_index(path, [("short", rejected)], monkeypatch)
    if case == "missing_hash":
        monkeypatch.delenv(view.INDEX_HASH_ENV)
    elif case == "wrong_hash":
        monkeypatch.setenv(view.INDEX_HASH_ENV, "0" * 64)
    elif case == "relative":
        monkeypatch.setenv(view.INDEX_PATH_ENV, "operator-index.json")
    elif case == "duplicate_key":
        raw = path.read_text(encoding="utf-8").replace(
            '"default_id":"short"', '"default_id":"short","default_id":"short"')
        path.write_text(raw, encoding="utf-8")
        monkeypatch.setenv(view.INDEX_HASH_ENV, file_hash(path))
    elif case == "oversized":
        monkeypatch.setattr(view, "MAX_INDEX_BYTES", 1)
    else:
        entry = document["archives"][0]
        if case == "duplicate_id":
            document["archives"].append(deepcopy(entry))
        elif case == "extra_key":
            entry["approved"] = True
        elif case == "unknown_default":
            document["default_id"] = "unknown"
        elif case == "empty":
            document["archives"] = []
        elif case == "too_many":
            document["archives"] = [{**entry, "id": f"archive-{i}"} for i in range(17)]
        elif case == "invalid_id":
            entry["id"] = "../short"
        elif case == "invalid_label":
            entry["label"] = "hidden\npath"
        elif case == "relative_archive":
            entry["path"] = "comparison.json"
        elif case == "wrong_archive_file":
            entry["path"] = str(rejected / "manifest.json")
        write(path, document)
        monkeypatch.setenv(view.INDEX_HASH_ENV, file_hash(path))
    result = view.platform_experiments()
    assert result["state"] == "UNAVAILABLE" and result["reason"] == "INVALID_SOURCE"
    assert result["comparison"] is None and "archives" not in result
    assert str(tmp_path) not in json.dumps(result)


def test_index_and_every_archive_are_rechecked_after_verification(rejected, tmp_path, monkeypatch):
    path = tmp_path / "operator-index.json"
    configure_index(path, [("short", rejected)], monkeypatch)
    original = view.verify_comparison_archive
    def changed(root):
        value = original(root)
        path.write_bytes(path.read_bytes() + b" ")
        return value
    monkeypatch.setattr(view, "verify_comparison_archive", changed)
    assert view.platform_experiments()["reason"] == "INVALID_SOURCE"


def test_index_entry_inventory_mutation_marks_only_that_archive_unavailable(
    rejected, tmp_path, monkeypatch
):
    configure_index(tmp_path / "index.json", [("short", rejected)], monkeypatch)
    original = view.verify_comparison_archive
    def changed(root):
        value = original(root)
        (root / "inputs/000.json").write_bytes(b"{}")
        return value
    monkeypatch.setattr(view, "verify_comparison_archive", changed)
    result = view.platform_experiments()
    assert result["comparison"] is None and result["reason"] == "INVALID_SOURCE"
    assert result["archives"] == [{"id": "short", "label": "Archive short", "available": False}]


@pytest.mark.parametrize("target", ["index", "archive", "ancestor"])
def test_index_rejects_symlink_boundaries(rejected, tmp_path, monkeypatch, target):
    path = tmp_path / "index.json"
    configure_index(path, [("short", rejected)], monkeypatch)
    original = Path.is_symlink
    linked = {"index": path, "archive": rejected / "comparison.json",
              "ancestor": rejected.parent}[target]
    monkeypatch.setattr(Path, "is_symlink", lambda value: value == linked or original(value))
    result = view.platform_experiments()
    assert result["comparison"] is None and result["reason"] == "INVALID_SOURCE"


def test_index_accepts_the_explicit_maximum_without_discovery(rejected, tmp_path, monkeypatch):
    roots = [(f"archive-{index}", rejected) for index in range(view.MAX_ARCHIVES)]
    configure_index(tmp_path / "index.json", roots, monkeypatch, default="archive-15")
    result = view.platform_experiments()
    assert result["selected_archive_id"] == "archive-15"
    assert len(result["archives"]) == 16
    assert all(entry["available"] is True for entry in result["archives"])


def test_archive_query_only_accepts_index_whitelist(client, rejected, tmp_path, monkeypatch):
    http, _ = client
    http.app.include_router(api.router)
    configure(rejected, monkeypatch)
    assert http.get("/research/platform/experiments?archive_id=short").status_code == 404
    configure_index(tmp_path / "index.json", [("short", rejected)], monkeypatch)
    response = http.get("/research/platform/experiments?archive_id=short")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json()["selected_archive_id"] == "short"
    for query in ("unknown", "not-approved", "Z" * 64):
        assert http.get(f"/research/platform/experiments?archive_id={query}").status_code == 404
    for query in ("", "../comparison.json", "Z" * 65, "%2Ftmp%2Fcomparison.json"):
        assert http.get(f"/research/platform/experiments?archive_id={query}").status_code == 422
