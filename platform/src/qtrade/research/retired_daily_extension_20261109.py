"""Explicit accepted retired-history reuse, with fresh empty refresh-year queries.

Empty anchors never establish price-basis continuity. The frozen initial history
remains the observation originally accepted, while both current-year responses
are queried again. Original capture, materialization, receipts and full QA remain.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from types import MethodType

from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from scripts import collect_dynamic_pool as collector

SCHEMA = "qtrade.accepted-retired-history-forward-policy.v1"
PROOF_SCHEMA = "qtrade.accepted-retired-history-forward-proof.v1"
POLICY = "VERIFIED_ACCEPTED_RETIRED_HISTORY_AND_FRESH_EMPTY_REFRESH_YEAR"
NATIVE_EXTEND = daily.extend_symbol
SAFE_CODES = {"VENDOR_QUERY_FAILED", "DYNAMIC_POOL_VENDOR_TERMINAL_PAGE_INCOMPLETE"} | {
    "RETIRED_FORWARD_" + code for code in (
        "POLICY_PATH", "POLICY_PIN", "POLICY_SCHEMA", "AUTHORITY", "EMPTY_ANCHOR_NOT_PROOF",
        "REFRESH_YEAR", "TARGETS", "TARGET_YEAR", "MEMBERS", "HISTORY_PINS", "LIVE_DISABLED",
        "TARGET_SCOPE", "SYMBOL_SCOPE", "REFRESH_SCOPE", "BASE_ORDER", "RETIREMENT_BEFORE_YEAR",
        "METADATA_DRIFT", "EMPTY_BASE_HISTORY", "BASE_YEAR_NOT_EMPTY", "HISTORY_WINDOWS",
        "INITIAL_HISTORY_PIN", "UNEXPECTED_NEW_YEAR_QUOTE", "REFRESH_WINDOW", "FRESH_EMPTY_RESPONSE",
        "HISTORY_CHANGED_IN_ASSEMBLY", "ATTEMPT_BOUND", "SEALED_ROOT", "ATTEMPTS_EXHAUSTED",
        "ATTEMPT_DIRECTORY_CONFLICT", "NESTED_COLLECTOR_CONTEXT", "ROOT_SCOPE", "MULTIPLE_SUCCESSES",
        "EMPTY_ANCHOR_CLAIM", "PROVENANCE_CHANGED", "REUSE_RECEIPT_CHANGED", "BASE_IDENTITY",
        "MEMBERSHIP_CHANGED", "RECEIPT_IDENTITY", "INCOMPLETE_SOURCE", "POLICY_NOT_USED",
    )}


def require(condition, code):
    if not condition:
        raise ValueError("RETIRED_FORWARD_" + code)


def read_policy(path: Path, expected: str) -> dict:
    path = Path(path)
    require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "POLICY_PATH")
    require(path.stat().st_size <= 8 * 1024**2 and pool.file_hash(path) == expected, "POLICY_PIN")
    policy = pool.read_json(path)
    require(policy.get("schema") == SCHEMA and policy.get("state") == "FROZEN", "POLICY_SCHEMA")
    require(policy.get("live_trading_enabled") is False and policy.get("paper_authority") is False
            and policy.get("historical_pit_certified") is False, "AUTHORITY")
    require(policy.get("empty_anchor_verified") is False, "EMPTY_ANCHOR_NOT_PROOF")
    require(type(policy.get("refresh_year")) is int and policy["refresh_year"] == 2026, "REFRESH_YEAR")
    targets = policy.get("target_days")
    require(isinstance(targets, list) and targets == sorted(set(targets)) and targets, "TARGETS")
    require(all(date.fromisoformat(day).year == policy["refresh_year"] for day in targets), "TARGET_YEAR")
    require(isinstance(policy.get("retired_metadata"), dict) and policy["retired_metadata"], "MEMBERS")
    require(isinstance(policy.get("historical_fragment_pins"), dict), "HISTORY_PINS")
    require(Path(policy["service_root"]).is_absolute(), "ROOT_SCOPE")
    return policy


def source_pins() -> dict:
    return {name: daily.pin(Path(module.__file__)) for name, module in (
        ("adapter", __import__(__name__, fromlist=["source_pins"])),
        ("native_daily", daily), ("native_pool", pool), ("native_collector", collector),
    )}


def eligible_base(root: Path, code: str, policy: dict) -> dict:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    contract, plan = (pool.read_json(root / name) for name in ("contract.json", "extension-plan.json"))
    require(root.resolve() == (Path(policy["service_root"])/"versions"/contract["end"]).resolve(), "ROOT_SCOPE")
    require(contract["end"] in policy["target_days"], "TARGET_SCOPE")
    require(code in contract["instruments"] and code in policy["retired_metadata"], "SYMBOL_SCOPE")
    year = policy["refresh_year"]
    require(plan["refresh_from_year"] == year and contract["end"].startswith(str(year)), "REFRESH_SCOPE")
    base = Path(plan["base_root"])
    base_contract = daily._verify_base(base, plan["base_pins"]["manifest.json"]["sha256"],
                                       plan["base_pins"]["quality-acceptance.json"]["sha256"])
    initial = policy["initial_accepted_base"]
    require(base_contract["end"] in [initial["end"], *policy["target_days"]]
            and initial["end"] <= base_contract["end"] < contract["end"]
            and contract["start"] == base_contract["start"] == initial["start"], "BASE_ORDER")
    require(base.resolve() == (Path(policy["service_root"])/"versions"/base_contract["end"]).resolve(), "ROOT_SCOPE")
    if base_contract["end"] == initial["end"]:
        require(base_contract["dataset_id"] == initial["dataset_id"], "BASE_IDENTITY")
    require(pool.digest(sorted(base_contract["instruments"])) == initial["members_sha256"]
            and sorted(contract["instruments"]) == sorted(base_contract["instruments"]), "MEMBERSHIP_CHANGED")
    expected = policy["retired_metadata"][code]
    require(date.fromisoformat(expected["outDate"]) < date(year, 1, 1), "RETIREMENT_BEFORE_YEAR")
    metadata = []
    for folder in (base, root):
        records = {row["code"]: row for row in pool.read_json(folder / "master.json")["rows"]}
        row = records[code]
        require(row.get("type") == "1" and {key: row.get(key) for key in ("ipoDate", "outDate")} == expected,
                "METADATA_DRIFT")
        metadata.append({key: row[key] for key in ("code", "ipoDate", "outDate", "type")})
    manifest = pool.read_json(base / "manifest.json")
    pair = daily._base_pair(base, code, base_contract, manifest)
    reused = []
    for basis, _ in daily.KINDS:
        require(any(pool.valid_bar(row) for row in pair[basis]["rows"]), "EMPTY_BASE_HISTORY")
        require(not any(row["date"] >= f"{year}-01-01" for row in pair[basis]["rows"]), "BASE_YEAR_NOT_EMPTY")
        fragments = [ref for ref in pair[basis]["fragments"] if int(ref["start"][:4]) < year]
        expected_names = {name for name in policy["historical_fragment_pins"]
                          if name.startswith(f"fragments/{code}/{basis}/")}
        require({ref["path"] for ref in fragments} == expected_names and expected_names, "HISTORY_WINDOWS")
        for ref in fragments:
            name = ref["path"]
            physical = policy["historical_fragment_pins"][name]
            require(manifest["files"].get(name) == physical and daily.pin(base / name) == physical,
                    "INITIAL_HISTORY_PIN")
            reused.append({"path": name, **physical})
    return {"contract": contract, "plan": plan, "base": base, "base_contract": base_contract,
            "pair": pair, "reused": reused, "metadata": metadata}


def proof(info: dict, captured: dict, policy: dict, policy_sha256: str) -> dict:
    return {"schema": PROOF_SCHEMA, "policy_sha256": policy_sha256,
            "initial_accepted_base": policy["initial_accepted_base"],
            "base_dataset_id": info["base_contract"]["dataset_id"],
            "base_end": info["base_contract"]["end"], "target_day": info["contract"]["end"],
            "metadata": info["metadata"], "reused_fragments": info["reused"],
            "refresh_year_fragments": {basis: [ref for ref in record["fragments"]
                if int(ref["start"][:4]) == policy["refresh_year"]] for basis, record in captured.items()},
            "empty_anchor_verified": False, "price_basis_continuity_claimed": False,
            "source_pins": source_pins(), "historical_pit_certified": False,
            "live_trading_enabled": False, "paper_authority": False}


def validate_capture(folder: Path, code: str, info: dict, captured: dict, year: int) -> None:
    contract = info["contract"]
    for basis, flag in daily.KINDS:
        record = captured[basis]
        pool._source_rows(record, code=code, start=contract["start"], end=contract["end"], adjustflag=flag)
        pool.verify_fragments(folder, record)
        require(not any(row["date"] >= f"{year}-01-01" for row in record["rows"]), "UNEXPECTED_NEW_YEAR_QUOTE")
        fresh = [ref for ref in record["fragments"] if int(ref["start"][:4]) == year]
        require(len(fresh) == 1 and fresh[0]["end"] == contract["end"], "REFRESH_WINDOW")
        actual = pool.read_json(folder / fresh[0]["path"])
        require(actual["rows"] == [] and actual["request"]["start_date"] == f"{year}-01-01"
                and actual["request"]["end_date"] == contract["end"], "FRESH_EMPTY_RESPONSE")
        expected = {ref["path"]: {key: ref[key] for key in ("bytes", "sha256")}
                    for ref in info["reused"] if f"/{basis}/" in ref["path"]}
        actual_history = {ref["path"]: {key: ref[key] for key in ("bytes", "sha256")}
                          for ref in record["fragments"] if int(ref["start"][:4]) < year}
        require(actual_history == expected, "HISTORY_CHANGED_IN_ASSEMBLY")


def extend_symbol(root: Path, code: str, *, policy_path: Path, policy_sha256: str,
                  capture_partitioned, vendor, maximum_attempts: int = 3) -> dict:
    root = Path(root)
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    policy = read_policy(policy_path, policy_sha256)
    require(type(maximum_attempts) is int and 1 <= maximum_attempts <= 3, "ATTEMPT_BOUND")
    require(code in policy["retired_metadata"] and daily.normalize_code(code) == code, "SYMBOL_SCOPE")
    contract = pool.read_json(root/"contract.json")
    require(contract["end"] in policy["target_days"]
            and root.resolve() == (Path(policy["service_root"])/"versions"/contract["end"]).resolve()
            and not any(p.is_symlink() for p in (root,*root.parents)), "ROOT_SCOPE")
    require(not (root / "manifest.json").exists(), "SEALED_ROOT")
    daily.recover_incomplete_symbol(root, code)
    previous = daily._receipts(root, code)
    for path in previous:
        receipt = pool.read_json(path)
        require(receipt["code"] == code and receipt["attempt"] == int(path.stem)
                and 1 <= receipt["attempt"] <= 3, "RECEIPT_IDENTITY")
        if receipt["state"] == "SUCCEEDED":
            return receipt
    require(len(previous) < maximum_attempts, "ATTEMPTS_EXHAUSTED")
    number = len(previous) + 1
    attempt = root / "candidates" / code / f"{number:03d}"
    require(not attempt.exists(), "ATTEMPT_DIRECTORY_CONFLICT")
    attempt.mkdir(parents=True)
    receipt = {"code": code, "attempt": number, "started_at": datetime.now(UTC).isoformat(),
               "state": "FAILED", "source_policy": POLICY, "empty_anchor_verified": False,
               "overlap_exact": False}
    try:
        info = eligible_base(root, code, policy)
        selected = attempt / "accepted-history-and-refresh-year"
        for ref in info["reused"]:
            daily.copy_exact(info["base"] / ref["path"], selected / ref["path"],
                             {key: ref[key] for key in ("bytes", "sha256")})
        captured = {}
        for basis, flag in daily.KINDS:
            request = {"code": code, "fields": pool.FIELDS, "start_date": info["contract"]["start"],
                       "end_date": info["contract"]["end"], "frequency": "d", "adjustflag": flag}
            captured[basis] = capture_partitioned(vendor, request, root=selected, basis=basis)
        validate_capture(selected, code, info, captured, policy["refresh_year"])
        committed = []
        for basis, _ in daily.KINDS:
            for ref in captured[basis]["fragments"]:
                path = root / ref["path"]
                daily.copy_exact(selected / ref["path"], path, daily.pin(selected / ref["path"]))
                committed.append(path)
            path = root / "raw" / code / f"{basis}.json"
            pool.write_json(path, captured[basis]); committed.append(path)
        pool.materialize_symbol(root, code)
        committed.append(root / "daily" / f"{code}.parquet")
        daily._sync_committed(committed)
        receipt.update(state="SUCCEEDED", retired_history_reuse_proof=proof(info, captured, policy, policy_sha256),
            reused_fragments=info["reused"], source_rows={key: len(value["rows"]) for key, value in captured.items()},
            new_session_rows={key: sum(row["date"] in info["plan"]["new_sessions"] for row in value["rows"])
                              for key, value in captured.items()})
    except Exception as error:
        message = str(error)
        receipt.update(error_type=type(error).__name__,
            error_code=message if message in SAFE_CODES else "RETIRED_FORWARD_OPERATION_FAILED",
            recovery_paths=daily._quarantine_partial(root, code, number))
    receipt["finished_at"] = datetime.now(UTC).isoformat()
    daily._write_receipt(root / "symbol-attempts" / code / f"{number:03d}.json", receipt)
    return receipt


@contextmanager
def collector_context(root: Path, policy_path: Path, policy_sha256: str):
    policy = read_policy(policy_path, policy_sha256)
    original = daily.extend_symbol
    require(original is NATIVE_EXTEND, "NESTED_COLLECTOR_CONTEXT")

    def dispatch(folder, code, **kwargs):
        require(Path(folder).resolve() == Path(root).resolve(), "ROOT_SCOPE")
        if code in policy["retired_metadata"]:
            return extend_symbol(folder, code, policy_path=policy_path, policy_sha256=policy_sha256, **kwargs)
        return original(folder, code, **kwargs)

    daily.extend_symbol = dispatch
    try:
        yield
    finally:
        daily.extend_symbol = original


def verify_version(root: Path, policy_path: Path, policy_sha256: str) -> dict:
    """Supplement provenance verification; the entire original auditor must follow."""
    root = Path(root)
    policy = read_policy(policy_path, policy_sha256)
    verified = []
    for code in policy["retired_metadata"]:
        receipts = daily._receipts(root, code)
        require(len(receipts) <= 3, "ATTEMPT_BOUND")
        success = [pool.read_json(path) for path in receipts if pool.read_json(path)["state"] == "SUCCEEDED"]
        require(len(success) <= 1, "MULTIPLE_SUCCESSES")
        require(bool(success), "INCOMPLETE_SOURCE")
        for receipt in success:
            require(receipt.get("source_policy") == POLICY, "POLICY_NOT_USED")
            require(receipt.get("empty_anchor_verified") is False and receipt.get("overlap_exact") is False,
                    "EMPTY_ANCHOR_CLAIM")
            info = eligible_base(root, code, policy)
            pair = {basis: pool.read_json(root / "raw" / code / f"{basis}.json") for basis, _ in daily.KINDS}
            validate_capture(root, code, info, pair, policy["refresh_year"])
            require(receipt["retired_history_reuse_proof"] == proof(info, pair, policy, policy_sha256), "PROVENANCE_CHANGED")
            require(receipt["reused_fragments"] == info["reused"], "REUSE_RECEIPT_CHANGED")
            verified.append(code)
    return {"state": "RETIRED_REUSE_PROVENANCE_VERIFIED_FULL_AUDIT_STILL_REQUIRED", "codes": verified,
            "full_qa_accepted": False, "live_trading_enabled": False, "paper_authority": False}


@contextmanager
def checkpoint_context(service, policy_path: Path, policy_sha256: str):
    """Count the explicitly new receipt policy without changing native progress QA.

    The native checkpoint only accepts its two original policy names. No receipt
    is relabelled. This same physical-count contract admits this additional
    policy; native checkpoint_progress still checks unchanged committed sources.
    Full provenance verification and the entire independent audit remain later.
    """
    from scripts import run_unified_daily_service as scheduler

    policy = read_policy(policy_path, policy_sha256)
    require("collection_checkpoint" not in vars(service), "NESTED_COLLECTOR_CONTEXT")
    native = service.collection_checkpoint

    def checkpoint(instance, target):
        if target not in policy["target_days"]:
            return native(target)
        root = instance.root / "versions" / target
        if not root.exists():
            return None
        contract = pool.read_json(root / "contract.json")
        codes = ["sh.510300", *contract["instruments"]]
        require(root.resolve() == (Path(policy["service_root"])/"versions"/target).resolve()
                and not any(path.is_symlink() for path in (root,*root.parents)), "ROOT_SCOPE")
        require(contract["end"] == contract["sessions"][-1] == target
                and len(codes) == len(set(codes))
                and all(daily.normalize_code(code) == code for code in codes)
                and pool.digest({k:v for k,v in contract.items() if k != "dataset_id"})
                == contract["dataset_id"], "RECEIPT_IDENTITY")
        maximum = instance.config.get("max_attempts_per_symbol",3)
        require(type(maximum) is int and maximum == 3, "ATTEMPT_BOUND")
        progress = daily.extension_progress(root,maximum_attempts=maximum)["progress"]
        completed = {}
        for code in codes:
            for path in daily._receipts(root,code):
                receipt = pool.read_json(path)
                if receipt.get("state") != "SUCCEEDED":
                    continue
                require(code not in completed and receipt.get("code") == code
                    and type(receipt.get("attempt")) is int
                    and receipt["attempt"] == int(path.stem) and 1 <= receipt["attempt"] <= maximum
                    and not any(p.is_symlink() for p in (path,*path.parents)), "RECEIPT_IDENTITY")
                source_policy = receipt.get("source_policy")
                if code in policy["retired_metadata"]:
                    require(source_policy == POLICY and receipt.get("empty_anchor_verified") is False
                        and receipt.get("overlap_exact") is False
                        and receipt["retired_history_reuse_proof"]["policy_sha256"] == policy_sha256
                        and receipt["retired_history_reuse_proof"]["target_day"] == target,
                        "PROVENANCE_CHANGED")
                else:
                    require(source_policy in {"VERIFIED_ANNUAL_REUSE","FULL_HISTORY_PAIR"}, "POLICY_NOT_USED")
                completed[code] = {"path":path.relative_to(root).as_posix(),"sha256":scheduler.file_hash(path)}
        require(progress["completed"] == len(completed) and progress["total"] == len(codes), "INCOMPLETE_SOURCE")
        result = {"target_day":target,"dataset_id":contract["dataset_id"],
            "contract_sha256":scheduler.file_hash(root/"contract.json"),"total":len(codes),
            "completed":completed,"failed":progress["failed"]}
        saved = instance.state["targets"][target].get("symbol_checkpoint")
        if saved:
            require(all(saved[k] == result[k] for k in ("target_day","dataset_id","contract_sha256","total"))
                and (saved["completed"] < len(completed) or saved["completed"] == len(completed)
                    and saved["receipts_sha256"] == scheduler.identity(completed)), "RECEIPT_IDENTITY")
        return result

    service.collection_checkpoint = MethodType(checkpoint,service)
    try:
        yield service
    finally:
        del service.collection_checkpoint
