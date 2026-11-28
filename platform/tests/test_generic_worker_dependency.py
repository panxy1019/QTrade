"""Worker dependency admission verifies real overlay bytes before import access."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys

import pytest

from qtrade.research import library_models
from scripts.run_general_research import configure_dependency_overlay


@pytest.fixture
def overlay_case(tmp_path, monkeypatch):
    root = tmp_path / "optional-dependencies"
    target = root / "site-packages"
    target.mkdir(parents=True)
    module_name = "verified_general_worker_dependency_probe"
    content = b"ORIGIN = 'verified-test-overlay'\n"
    (target / (module_name + ".py")).write_bytes(content)
    manifest = root / "overlay-manifest.json"
    manifest.write_text(json.dumps({
        "pythonpath_overlay": str(target),
        "physical_bytes": len(content),
        "files": {module_name + ".py": {
            "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
        }},
    }))
    monkeypatch.setenv(library_models.OVERLAY_ROOT_ENV, str(root))
    monkeypatch.setenv(library_models.OVERLAY_PIN_ENV,
                       hashlib.sha256(manifest.read_bytes()).hexdigest())
    monkeypatch.setattr(sys, "path", list(sys.path))
    yield root, target, manifest, module_name
    sys.modules.pop(module_name, None)


def test_no_overlay_keeps_existing_import_paths(monkeypatch):
    monkeypatch.delenv(library_models.OVERLAY_ROOT_ENV, raising=False)
    monkeypatch.delenv(library_models.OVERLAY_PIN_ENV, raising=False)
    before = list(sys.path)
    configure_dependency_overlay()
    assert sys.path == before


@pytest.mark.parametrize("missing", [library_models.OVERLAY_ROOT_ENV,
                                     library_models.OVERLAY_PIN_ENV])
def test_partial_overlay_cannot_add_import_paths(overlay_case, monkeypatch, missing):
    monkeypatch.delenv(missing)
    before = list(sys.path)
    with pytest.raises(ValueError, match="DEPENDENCY_OVERLAY_EXPLICIT_PIN"):
        configure_dependency_overlay()
    assert sys.path == before


def test_verified_overlay_dependency_is_importable(overlay_case, monkeypatch):
    _, target, _, name = overlay_case
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    configure_dependency_overlay()
    module = importlib.import_module(name)
    assert module.ORIGIN == "verified-test-overlay"
    assert module.__file__ == str(target / (name + ".py"))


@pytest.mark.parametrize("tamper", ["manifest_pin", "dependency_bytes", "outside_pythonpath"])
def test_unverified_overlay_never_enters_import_paths(overlay_case, monkeypatch, tamper):
    _, target, manifest, name = overlay_case
    if tamper == "manifest_pin":
        monkeypatch.setenv(library_models.OVERLAY_PIN_ENV, "0" * 64)
    elif tamper == "dependency_bytes":
        (target / (name + ".py")).write_bytes(b"ORIGIN = 'unverified'\n")
    else:
        value = json.loads(manifest.read_bytes())
        value["pythonpath_overlay"] = str(target.parent / "unverified")
        manifest.write_text(json.dumps(value))
        monkeypatch.setenv(library_models.OVERLAY_PIN_ENV,
                           hashlib.sha256(manifest.read_bytes()).hexdigest())
    before = list(sys.path)
    with pytest.raises(ValueError, match="DEPENDENCY_OVERLAY_"):
        configure_dependency_overlay()
    assert sys.path == before
