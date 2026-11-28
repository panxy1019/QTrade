"""Controlled public-column admission tests, not market Alpha evidence."""
import copy
import json

import pytest

from qtrade.research.qlib_core import feature_registry as registry
from qtrade.research.qlib_core import public_feature_bridge as bridge


def selection(names):
    return {"feature_set_id": "composed_v1", "factor_ids": ["public10."+name for name in names],
            "feature_recipe": [{"set": "public10", "name": name} for name in names]}


def test_public_features_use_fixed_references_not_executable_formula_input():
    original = bridge.descriptor()
    spec = selection(["amihud20", "momentum252_skip21"])
    resolved = registry.resolve(spec, {"public10": original})
    metadata = registry.resolve_prepared_metadata(spec, {"public10": original})
    assert metadata == resolved
    assert resolved["factor_ids"] == spec["factor_ids"]
    assert resolved["factor_refs"] == [original["factor_refs"][1], original["factor_refs"][0]]
    assert len(original["factor_ids"]) == 10
    assert "natr14_low" not in original["factor_ids"]
    assert original["historical_pit_certified"] is False
    assert bridge.verify_definition(json.loads(json.dumps(original))) == original


def test_changed_formula_or_version_is_rejected_before_reading_values():
    actual = bridge.descriptor()
    damaged = copy.deepcopy(actual)
    damaged["definitions"][0]["formula"] = "future_close"
    with pytest.raises(ValueError, match="DEFINITION_CHANGED"):
        registry.resolve(selection([bridge.NAMES[0]]), {"public10": damaged})
    damaged = copy.deepcopy(actual)
    damaged["factor_refs"][0]["definition_sha256"] = "0"*64
    with pytest.raises(ValueError, match="DEFINITION_CHANGED"):
        registry.resolve_prepared_metadata(selection([bridge.NAMES[0]]), {"public10": damaged})


def test_missing_turnover_cannot_be_selected_or_registered_by_a_client():
    with pytest.raises(ValueError, match="UNKNOWN_COLUMN"):
        registry.validate_feature_selection(selection(["turnover_crowding20_low"]))
    request = selection([bridge.NAMES[0]])
    request["feature_recipe"][0]["path"] = "/arbitrary/server/file"
    with pytest.raises(ValueError, match="RECIPE_FIELDS"):
        registry.validate_feature_selection(request)
