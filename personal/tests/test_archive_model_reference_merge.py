"""Merge metadata only after each original context's physical verifier succeeds."""

import copy

import pytest

from qtrade.api import general_research_archive as archive


@pytest.fixture
def contexts(monkeypatch):
    contexts = [{"profile_path": "one"}, {"profile_path": "two"}]
    row = {
        "id": "c" * 64,
        "model_id": "ridge",
        "dataset_id": "d" * 64,
        "train_start": "2024-01-02",
        "train_end": "2024-12-31",
        "submission_allowed": False,
        "reason": "HISTORICAL_PROFILE_ONLY",
    }
    rows = [copy.deepcopy(row), copy.deepcopy(row)]

    def read(context, operation, *args):
        if operation == "jobs":
            return []
        index = contexts.index(context)
        return {
            "read_only": True,
            "submission_allowed": False,
            "profile_sha256": ("a" if index == 0 else "b") * 64,
            "models": [rows[index]],
        }

    monkeypatch.setattr(archive, "contexts", lambda: contexts)
    monkeypatch.setattr(archive, "_read_context", read)
    return rows


def test_identical_verified_model_references_merge_without_authority_or_job_changes(contexts):
    result = archive.read("models")
    assert len(result["models"]) == 1
    row = result["models"][0]
    assert row["source_profile_sha256s"] == ["a" * 64, "b" * 64]
    assert row["profile_sha256"] == "a" * 64
    assert row["submission_allowed"] is False
    assert result["read_only"] is True and result["submission_allowed"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_id", "e" * 64),
        ("model_id", "catboost"),
        ("train_end", "2025-12-31"),
        ("submission_allowed", True),
    ],
)
def test_same_model_id_with_conflicting_verified_metadata_is_not_deduplicated(
    contexts, field, value
):
    contexts[1][field] = value
    with pytest.raises(ValueError, match="ARCHIVE_MODEL_COLLISION"):
        archive.read("models")
