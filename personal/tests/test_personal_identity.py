"""Synthetic isolation admission only; no services, native fit or credentials."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal import identity, runtime
from qtrade.research.workflow_queue import seal, unseal


@pytest.fixture
def identity_case(tmp_path):
    root = tmp_path / "personal-runtime"
    private, static, logs, cache, temporary = (
        root / name for name in ("private", "static", "logs", "cache", "temporary")
    )
    for path in (private, static, logs, cache, temporary):
        path.mkdir(parents=True)
    (static / "index.html").write_text("synthetic static build", encoding="utf-8")
    dataset, preparation = tmp_path / "fixed-dataset", tmp_path / "fixed-preparation"
    dataset.mkdir()
    preparation.mkdir()
    profile = {
        "schema_version": "qtrade.general-research-profile.v2", "source_revision": "a" * 40,
        "runtime_source_sha256": "b" * 64, "spool_root": str(root / "queue"),
        "output_root": str(root / "native-output"), "python": sys.executable,
        "execution_backend": "qlib_core", "frozen_models": [],
        "datasets": [{"id": "synthetic", "label": "synthetic admission fixture",
                      "root": str(dataset), "manifest_sha256": "c" * 64,
                      "dataset_contract_sha256": "d" * 64, "acceptance_sha256": "e" * 64,
                      "wiring_only": True, "preparation_root": str(preparation),
                      "preparation_sha256": "f" * 64}],
    }
    profile_path = private / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    source = Path(identity.__file__).resolve().parents[4]
    value = {
        "schema_version": identity.SCHEMA, "namespace": "personal-unit-test",
        "cookie_name": "qtrade_personal_research_session",
        "session_audience": "qtrade.personal.unit-test", "browser_origin": "http://localhost:8134",
        "listen_port": 8136, "source_root": str(source), "runtime_root": str(root),
        "profile_path": str(profile_path), "profile_sha256": file_hash(profile_path),
        "static_root": str(static), "worker_log": str(logs / "worker.log"),
        "analysis_root": str(root / "analysis"), "cache_root": str(cache),
        "temporary_root": str(temporary), "protected_roots": [str(tmp_path / "old-runtime")],
        "read_only_roots": [str(dataset), str(preparation)],
        "identity_sources": {name: file_hash(source / name)
                             for name in identity.IDENTITY_SOURCE_FILES},
    }
    # Deliberately fake test material. No production key is created or consumed.
    secrets = {
        "QTRADE_RESEARCH_USER": "synthetic-personal-user",
        "QTRADE_RESEARCH_PASSWORD_HASH": "pbkdf2_sha256$100000$" + "01" * 16 + "$" + "02" * 32,
        "QTRADE_RESEARCH_SESSION_KEY": "synthetic-personal-session-only-" * 2,
        "QTRADE_GENERAL_RESEARCH_SECRET": "synthetic-personal-queue-only-" * 2,
    }
    secrets_file = private / "synthetic-secrets.json"
    secrets_file.write_text(json.dumps(secrets), encoding="utf-8")
    secrets_file.chmod(0o600)
    return value, profile, profile_path, secrets_file


def save_profile(case, profile):
    value, _, path, _ = case
    path.write_text(json.dumps(profile), encoding="utf-8")
    value["profile_sha256"] = file_hash(path)


def write_contract(case):
    value, _, profile, _ = case
    path = profile.parent / "identity.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path, file_hash(path)


def test_exact_contract_is_read_only_and_binds_sources_and_fixed_inputs(identity_case):
    value, _, profile, _ = identity_case
    root = Path(value["runtime_root"])
    before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    checked = identity.validate_identity(value)
    assert checked.profile_path == profile
    assert checked.listen_port == 8136 and checked.browser_origin.endswith(":8134")
    assert checked.cookie_name != identity.DEFAULT_COOKIE
    assert checked.read_only_roots == tuple(Path(path) for path in value["read_only_roots"])
    assert not checked.worker_log.exists()
    assert not (root / "queue").exists() and not (root / "native-output").exists()
    assert {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("mutation,code", [
    (lambda v: v.update(capital=30000), "FIELDS"),
    (lambda v: v.update(cookie_name=identity.DEFAULT_COOKIE), "COOKIE"),
    (lambda v: v.update(cookie_name="bad;name"), "COOKIE"),
    (lambda v: v.update(session_audience=""), "NAMESPACE"),
    (lambda v: v.update(listen_port=8116), "LISTEN_PORT"),
    (lambda v: v.update(listen_port=True), "LISTEN_PORT"),
    (lambda v: v.update(browser_origin="http://localhost:8114"), "BROWSER_ORIGIN"),
    (lambda v: v.update(browser_origin="http://localhost:8134/x"), "BROWSER_ORIGIN"),
    (lambda v: v.update(profile_sha256="0" * 64), "PROFILE_PIN"),
    (lambda v: v["identity_sources"].update({identity.IDENTITY_SOURCE_FILES[0]: "0" * 64}),
     "IDENTITY_SOURCE_PIN"),
    (lambda v: v.update(read_only_roots=v["read_only_roots"][:1]), "EXACT_PINNED_INPUT_ROOTS"),
    (lambda v: v.update(protected_roots=[]), "PROTECTED_ROOTS"),
    (lambda v: v.update(protected_roots=[v["runtime_root"]]), "PROTECTED_RUNTIME_OVERLAP"),
    (lambda v: v.update(cache_root=v["temporary_root"]), "WRITABLE_ROOT_OVERLAP"),
    (lambda v: v.update(analysis_root=v["runtime_root"]), "WRITABLE_ROOT_OUTSIDE_RUNTIME"),
])
def test_ambiguous_or_mainline_contract_is_rejected_before_writes(identity_case, mutation, code):
    value = copy.deepcopy(identity_case[0])
    mutation(value)
    with pytest.raises(ValueError, match=code):
        identity.validate_identity(value)
    assert not Path(value["worker_log"]).exists()


def test_profile_cannot_reuse_an_old_spool_or_seed_old_models(identity_case):
    value, profile, _, _ = identity_case
    old_spool = Path(value["protected_roots"][0]) / "queue"
    save_profile(identity_case, {**profile, "spool_root": str(old_spool)})
    with pytest.raises(ValueError, match="WRITABLE_ROOT_OUTSIDE_RUNTIME"):
        identity.validate_identity(value)
    save_profile(identity_case, {**profile, "frozen_models": [{"id": "old-model"}]})
    with pytest.raises(ValueError, match="INITIAL_FROZEN_MODELS_EMPTY"):
        identity.validate_identity(value)


def test_contract_file_pin_and_alias_are_checked(identity_case, tmp_path):
    contract, pin = write_contract(identity_case)
    assert identity.load_identity(contract, pin).namespace == "personal-unit-test"
    contract.write_bytes(contract.read_bytes() + b" ")
    with pytest.raises(ValueError, match="CONTRACT_PIN"):
        identity.load_identity(contract, pin)
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(Path(identity_case[0]["runtime_root"]), target_is_directory=True)
    except OSError:
        pytest.skip("The OS does not allow this user to create symlinks")
    with pytest.raises(ValueError, match="PATH_ALIAS"):
        identity.plain_path(str(alias / "private" / "profile.json"))


def test_personal_api_allowlist_discards_all_ambient_mainline_views(identity_case, monkeypatch):
    value, _, _, secrets_file = identity_case
    checked = identity.validate_identity(value)
    poison = {
        "QTRADE_GENERAL_ARCHIVE_SOURCE", "QTRADE_GENERAL_ARCHIVE_PROFILE",
        "QTRADE_GENERAL_ARCHIVE_PROFILE_SHA256", "QTRADE_GENERAL_ARCHIVE_ANALYSIS_ROOT",
        "QTRADE_GENERAL_ARCHIVE_CONTEXTS", "QTRADE_GENERAL_ARCHIVE_CONTEXTS_SHA256",
        "QTRADE_PAPER_ACCOUNT_INDEX", "QTRADE_PAPER_ACCOUNT_INDEX_SHA256",
        "QTRADE_LIBRARY_COMPARISON_INDEX", "QTRADE_LIBRARY_COMPARISON_INDEX_SHA256",
        "QTRADE_UNIFIED_DAILY_ROOT", "QTRADE_UNIFIED_DAILY_PUBLIC_ROOT",
        "QTRADE_RESEARCH_DEPENDENCY_ROOT", "QTRADE_RESEARCH_DEPENDENCY_MANIFEST_SHA256",
        "QTRADE_RESEARCH_QUEUE_KEY", "QTRADE_RESEARCH_QUEUE_SECRET", "UNRELATED_SECRET",
        "MLFLOW_TRACKING_URI", "PYTHONSTARTUP",
    }
    for name in poison:
        monkeypatch.setenv(name, "synthetic-forbidden-mainline-setting")
    environment = runtime.personal_environment(checked, secrets_file)
    assert not poison.intersection(environment)
    assert environment["LIVE_TRADING_ENABLED"] == "false"
    assert environment["QTRADE_RESEARCH_COOKIE_NAME"] == checked.cookie_name
    assert environment["QTRADE_RESEARCH_SESSION_AUDIENCE"] == checked.session_audience
    assert environment["QTRADE_GENERAL_RESEARCH_ANALYSIS_ROOT"] == str(checked.analysis_root)
    for name in ("HOME", "XDG_CACHE_HOME", "USERPROFILE"):
        assert environment[name] == str(checked.cache_root)
    for name in ("TMPDIR", "TEMP", "TMP"):
        assert environment[name] == str(checked.temporary_root)
    assert environment["PYTHONPATH"].split(os.pathsep) == [
        str(checked.source_root / "src"), str(checked.source_root),
    ]


def test_shared_key_or_legacy_secret_alias_is_rejected(identity_case):
    checked = identity.validate_identity(identity_case[0])
    path = identity_case[3]
    values = json.loads(path.read_text())
    values["QTRADE_GENERAL_RESEARCH_SECRET"] = values["QTRADE_RESEARCH_SESSION_KEY"]
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="INDEPENDENT_KEYS"):
        runtime.personal_environment(checked, path)
    values["QTRADE_RESEARCH_WORKBENCH_SECRET"] = values.pop("QTRADE_GENERAL_RESEARCH_SECRET")
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="SECRET_FIELDS"):
        runtime.personal_environment(checked, path)


def test_configure_reuses_profile_admission_without_starting_a_process(identity_case, monkeypatch):
    contract, pin = write_contract(identity_case)
    before = dict(os.environ)
    checked_calls = []
    monkeypatch.setattr(runtime, "load_profile", lambda _: SimpleNamespace(
        require_write_backend=lambda: checked_calls.append("profile-write-backend")))
    monkeypatch.setattr(runtime, "configured_analysis_root", lambda *a, **k: checked_calls.append(
        "analysis-root"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail(
        "configure started a process"))
    try:
        os.environ["QTRADE_PAPER_ACCOUNT_INDEX"] = "synthetic-forbidden-index"
        os.environ["LIVE_TRADING_ENABLED"] = "false"
        checked = runtime.configure_personal(contract=contract, contract_sha256=pin,
                                             secrets_file=identity_case[3])
        assert "QTRADE_PAPER_ACCOUNT_INDEX" not in os.environ
        assert checked_calls == ["profile-write-backend", "analysis-root"]
        assert not checked.worker_log.exists()
        assert os.environ["QTRADE_RESEARCH_SESSION_AUDIENCE"] == checked.session_audience
    finally:
        os.environ.clear()
        os.environ.update(before)


def test_failed_profile_admission_restores_environment_and_creates_nothing(
    identity_case, monkeypatch,
):
    contract, pin = write_contract(identity_case)
    before = dict(os.environ)
    monkeypatch.setattr(runtime, "load_profile", lambda _: (_ for _ in ()).throw(ValueError(
        "GENERAL_RESEARCH_SOURCE_CHANGED")))
    try:
        os.environ["LIVE_TRADING_ENABLED"] = "false"
        expected = dict(os.environ)
        with pytest.raises(ValueError, match="SOURCE_CHANGED"):
            runtime.configure_personal(contract=contract, contract_sha256=pin,
                                       secrets_file=identity_case[3])
        assert dict(os.environ) == expected
        assert not Path(identity_case[0]["worker_log"]).exists()
    finally:
        os.environ.clear()
        os.environ.update(before)


def test_live_true_is_rejected_before_contract_or_credentials_are_read(monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    monkeypatch.setattr(runtime, "load_identity", lambda *a: pytest.fail("read a contract"))
    with pytest.raises(ValueError, match="LIVE_DISABLED"):
        runtime.configure_personal(contract=Path("unread"), contract_sha256="0" * 64,
                                   secrets_file=Path("unread"))


def test_independent_queue_keys_cross_reject_without_rewriting_envelopes():
    mainline, personal = "synthetic-mainline-key-" * 3, "synthetic-personal-key-" * 3
    payload = {"schema_version": "synthetic-test", "profile_sha256": "a" * 64}
    old, new = seal(payload, mainline), seal(payload, personal)
    before = copy.deepcopy((old, new))
    assert unseal(old, mainline) == unseal(new, personal) == payload
    for envelope, wrong in ((old, personal), (new, mainline)):
        with pytest.raises(ValueError, match="QUEUE_SIGNATURE_MISMATCH"):
            unseal(envelope, wrong)
    assert (old, new) == before


def test_personal_cli_has_no_service_or_job_launch_path(identity_case, monkeypatch, capsys):
    from scripts import serve_personal_research as cli

    checked = identity.validate_identity(identity_case[0])
    monkeypatch.setattr(cli, "configure_personal", lambda **kwargs: checked)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail(
        "identity validation started a process"))
    arguments = [
        "serve_personal_research", "--identity-contract", "synthetic-identity.json",
        "--identity-contract-sha256", "0" * 64, "--secrets-file", "synthetic-secrets.json",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "VALIDATED_IDENTITY_ONLY"
    assert result["service_started"] is result["research_submission_allowed"] is False
    assert result["live_trading_enabled"] is False
    assert not checked.worker_log.exists()
    monkeypatch.setattr(sys, "argv", [*arguments, "--start"])
    with pytest.raises(SystemExit):
        cli.main()
