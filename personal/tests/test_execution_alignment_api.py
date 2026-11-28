"""Real in-process HTTP admission, independent of economic-run acceptance."""

# ruff: noqa: F811
from __future__ import annotations

import pytest
from test_general_research_feature_recipes_api import post, recipe_case  # noqa: F401
from test_general_research_jobs import general_case  # noqa: F401


@pytest.mark.parametrize("horizon", [1, 5])
def test_matching_open_window_is_frozen_in_the_queued_request(recipe_case, horizon):
    service, body, _, _, _ = recipe_case
    body["spec"].update(label_id=f"hfq_next_open_{horizon}session_v1",
                        policy_ids=[f"open_aligned_top20_{horizon}session"],
                        processor_recipe_id="zscore_train_cs_rank_label_v1")
    response = post(recipe_case)
    assert response.status_code == 202, response.text
    selected, _ = service.selection(body["spec"])
    assert selected["label_id"] == body["spec"]["label_id"]
    assert selected["policy_ids"] == body["spec"]["policy_ids"]
    assert selected["processor_recipe_id"] == "zscore_train_cs_rank_label_v1"


@pytest.mark.parametrize("label,policy", [
    ("hfq_next_open_1session_v1", "open_aligned_top20_5session"),
    ("hfq_next_open_5session_v1", "open_aligned_top20_1session"),
    ("hfq_next_open_5session_v1", "topk_dropout"),
    ("hfq_next_close_v1", "open_aligned_top20_1session"),
])
def test_mismatched_window_cannot_create_a_queued_job(recipe_case, label, policy):
    service, body, _, _, _ = recipe_case
    body["spec"].update(label_id=label, policy_ids=[policy])
    response = post(recipe_case)
    assert response.status_code == 422, response.text
    assert not (service.spool / body["job_id"]).exists()


def test_native_rank_model_metadata_is_checkable_before_cost_reuse(recipe_case, tmp_path):
    from pathlib import Path

    from test_general_research_reuse_admission import frozen_selection

    from qtrade.research.data_versions import file_hash
    from qtrade.research.qlib_core import label_registry, processor_registry, runner

    service, body, _, _, _ = recipe_case
    label = "hfq_next_open_5session_v1"
    recipe = label_registry.descriptor(label)
    repo = Path(runner.__file__).resolve().parents[4]

    def selected_identity(identity):
        identity.update(processor=processor_registry.descriptor(processor_registry.RANK),
                        label_id=label, label_recipe=recipe, label_binding={"recipe": recipe})
        identity["source_sha256"][label_registry.SOURCE_FILE] = file_hash(repo/label_registry.SOURCE_FILE)

    frozen_selection(recipe_case, tmp_path, feature_set="native9", robust=True,
                     identity_change=selected_identity)
    body["spec"].update(processor_recipe_id=processor_registry.RANK, label_id=label,
                        policy_ids=["open_aligned_top20_5session"],
                        costs={"buy_cost_bps": "0", "sell_cost_bps": "0", "min_cost": "0"})
    response = post(recipe_case)
    assert response.status_code == 202, response.text
    row = service.model_catalog_row(service.frozen_models[body["spec"]["frozen_model_id"]])
    assert row["reuse_binding"]["state"] == "CHECKABLE"
    assert row["reuse_binding"]["processor_recipe_id"] == processor_registry.RANK


def test_modified_rank_learning_recipe_cannot_masquerade_as_frozen_metadata():
    from qtrade.research.general_research_features import processor_metadata
    from qtrade.research.qlib_core import processor_registry

    recipe = processor_registry.descriptor(processor_registry.RANK)
    assert processor_metadata({"processor": recipe}) == recipe
    recipe["label_normalization"] = "USE_VALIDATION_AND_TEST_LABELS"
    with pytest.raises(ValueError, match="FROZEN_PROCESSOR_UNDETERMINED"):
        processor_metadata({"processor": recipe})
