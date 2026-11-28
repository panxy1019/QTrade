"""Small software fixtures; these never certify actual 4000-stock history."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from test_research_dataset_acceptance import _add_benchmark, _fixture

from qtrade.research import dynamic_pool as pool
from qtrade.research.research_dataset_acceptance import audit_dataset
from scripts.import_dynamic_pool_staging import import_dataset


def tree(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): pool.file_hash(path)
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def case(tmp_path: Path) -> dict:
    baseline = tmp_path / "baseline"
    _fixture(baseline)
    _add_benchmark(baseline)
    staged = tmp_path / "incoming"
    staged.mkdir()
    shutil.copytree(baseline / "raw", staged / "payload/raw")
    shutil.copytree(baseline / "fragments", staged / "payload/fragments")
    shutil.copyfile(baseline / "contract.json", staged / "contract.json")
    pool.write_json(baseline / "attempts/failed.receipt.json", {"state": "FAILED"})
    pool.write_json(staged / "payload/attempts/failed.receipt.json", {"state": "FAILED"})
    return {"baseline_root": baseline, "staged_payload": staged / "payload",
            "staged_contract": staged / "contract.json", "output_root": tmp_path / "new",
            "contract_sha256": pool.file_hash(baseline / "contract.json"),
            "expected_instruments": 1}


def test_complete_baseline_pair_exact_copy_and_independent_audit(case: dict) -> None:
    before = {name: tree(case[name]) for name in ("baseline_root", "staged_payload")}
    report = import_dataset(**case)
    output = case["output_root"]
    assert report["selected_source_counts_including_etf"] == {"baseline": 2}
    assert report["stock_count"] == 1 and not report["formal_experiments_allowed"]
    for name in ("baseline_root", "staged_payload"):
        assert tree(case[name]) == before[name]
    for name in ("contract.json", "master.json", "calendar.json", "universe.json",
                 "raw/sh.600000/raw.json", "raw/sh.600000/hfq.json"):
        assert (output / name).read_bytes() == (case["baseline_root"] / name).read_bytes()
    accepted = audit_dataset(output, wiring_only=True)
    assert accepted["state"] == "WIRING_ONLY"
    assert accepted["market_benchmark"]["state"] == "SOURCE_RECONSTRUCTION_PASSED"
    assert not accepted["formal_experiments_allowed"]


def test_incomplete_baseline_uses_whole_staged_pair_and_discloses_rows(case: dict) -> None:
    (case["baseline_root"] / "raw/sh.600000/hfq.json").unlink()
    root = case["staged_payload"]
    source = root / "raw/sh.600000/raw.json"
    document = pool.read_json(source)
    fragment_path = root / document["fragments"][0]["path"]
    fragment = pool.read_json(fragment_path)
    fragment["rows"][0]["volume"] = "200000"
    # Rebuild a real fixture assembly; source timestamps stay untouched.
    document["rows"] = fragment["rows"]
    pool.write_json(fragment_path, fragment, immutable=False)
    document["fragments"][0].update(bytes=fragment_path.stat().st_size,
                                     sha256=pool.file_hash(fragment_path))
    pool.write_json(source, document, immutable=False)
    baseline_before, staged_before = tree(case["baseline_root"]), tree(root)
    report = import_dataset(**case)
    assert report["different_rows"] == 1
    assert report["selected_source_counts_including_etf"] == {"baseline": 1, "staged": 1}
    for kind in ("raw", "hfq"):
        name = f"raw/sh.600000/{kind}.json"
        assert (case["output_root"] / name).read_bytes() == (root / name).read_bytes()
    assert tree(case["baseline_root"]) == baseline_before and tree(root) == staged_before
    value = audit_dataset(case["output_root"], wiring_only=True)
    assert value["actual_covered_instruments"] == 1


@pytest.mark.parametrize("failure", ["contract", "output", "live", "nested"])
def test_preflight_rejection_leaves_sources_unchanged(
    case: dict, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    if failure == "contract":
        case["contract_sha256"] = "0" * 64
    elif failure == "output":
        case["output_root"].mkdir()
    elif failure == "live":
        monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    else:
        case["output_root"] = case["baseline_root"] / "nested"
    before = tree(case["baseline_root"])
    with pytest.raises(ValueError, match="POOL_IMPORT"):
        import_dataset(**case)
    assert tree(case["baseline_root"]) == before


@pytest.mark.parametrize("failure", ["bytes", "escape", "windows_separator"])
def test_staged_fragment_tamper_stops_even_with_complete_baseline(case: dict, failure: str) -> None:
    root = case["staged_payload"]
    path = root / "raw/sh.600000/raw.json"
    document = pool.read_json(path)
    if failure == "bytes":
        fragment = root / document["fragments"][0]["path"]
        fragment.write_bytes(fragment.read_bytes() + b" ")
    else:
        reference = document["fragments"][0]
        reference["path"] = "../escape.json" if failure == "escape" else (
            reference["path"].replace("/", "\\"))
        pool.write_json(path, document, immutable=False)
    before = tree(case["baseline_root"])
    with pytest.raises(ValueError, match="(POOL_IMPORT|DYNAMIC_POOL)"):
        import_dataset(**case)
    assert tree(case["baseline_root"]) == before
    assert not (case["output_root"] / "manifest.json").exists()
    assert not (case["output_root"] / "quality-acceptance.json").exists()
    assert (case["output_root"] / "import-failed.json").is_file()
