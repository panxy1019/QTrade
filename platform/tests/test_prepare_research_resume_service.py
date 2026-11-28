"""Path admission for the real copied-operator layout; no credential values."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest


@pytest.fixture
def copied_helper(tmp_path):
    round_root = tmp_path / "resume4000"
    operators = round_root / "operators"
    operators.mkdir(parents=True)
    round_root = round_root.resolve()
    operators = round_root / "operators"
    source = Path(__file__).resolve().parents[1] / "scripts/prepare_research_resume_service.py"
    helper = operators / "prepare_research_resume_service_v2.py"
    shutil.copyfile(source, helper)
    spec = importlib.util.spec_from_file_location("copied_resume_helper", helper)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return round_root, module


@pytest.mark.parametrize("private_name", ["private", "research-web/private-login"])
def test_copied_operator_allows_private_sibling_inside_round(copied_helper, private_name):
    round_root, module = copied_helper
    private = round_root / private_name
    module.private_layout(private, round_root / "source410", round_root / "research-web/static")
    assert not private.exists()


@pytest.mark.parametrize("private_name", [
    "source410", "source410/private", "research-web/static", "research-web/static/private",
    "operators", "operators/private", ".", "research-web",
])
def test_copied_operator_rejects_protected_overlap(copied_helper, private_name):
    round_root, module = copied_helper
    with pytest.raises(ValueError, match="^RESEARCH_RESUME_DISJOINT_PRIVATE_ROOT$"):
        module.private_layout(round_root / private_name,
                              round_root / "source410", round_root / "research-web/static")


def test_copied_operator_rejects_private_ancestor_of_script_directory(copied_helper):
    round_root, module = copied_helper
    # Keep source/static outside this round so only the script-directory guard
    # can reject making the entire round a credentials directory.
    with pytest.raises(ValueError, match="^RESEARCH_RESUME_DISJOINT_PRIVATE_ROOT$"):
        module.private_layout(round_root, round_root.parent / "source410",
                              round_root.parent / "static")
