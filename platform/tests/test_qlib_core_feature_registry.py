"""Recipe/projection software checks; fixtures are not Alpha158 numerical evidence."""

from __future__ import annotations

import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research import library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import data, features, runner
from qtrade.research.qlib_core import feature_registry as registry
from qtrade.research.workflow import digest


def selection(recipe):
    return {
        "feature_set_id": "composed_v1",
        "feature_recipe": recipe,
        "factor_ids": [r["set"] + "." + r["name"] for r in recipe],
    }


def test_metadata_does_not_import_native_runtime_and_themes_partition_all158():
    child = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
from qtrade.research.qlib_core.feature_registry import catalog, resolve_prepared_metadata
from qtrade.research.qlib_core.features import descriptor
value=catalog()
assert len(value['allowed_sets']['alpha158'])==158
resolved=resolve_prepared_metadata({'feature_set_id':'composed_v1',
    'factor_ids':['native9.momentum20'],
    'feature_recipe':[{'set':'native9','name':'momentum20'}]},
    {'native9':descriptor('native9')})
assert resolved['factor_ids']==['native9.momentum20']
assert 'qlib' not in sys.modules
""",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert child.returncode == 0, child.stderr
    names = [row["name"] for theme in registry.THEMES for row in registry.theme_recipe(theme)]
    assert len(names) == len(set(names)) == 158
    assert set(names) == set(registry.ALPHA158_NAMES)
    assert registry.theme_recipe("price_trend")[:5] == [
        {"set": "alpha158", "name": "ROC" + str(w)} for w in registry.WINDOWS
    ]


def test_pure_prepared_metadata_matches_runtime_composition_without_claiming_provenance(
    monkeypatch,
):
    native = features.descriptor("native9")
    # An intentionally synthetic self-consistent descriptor demonstrates that
    # metadata self-consistency is not upstream expression provenance/authority.
    body = {
        key: value for key, value in native.items() if key not in {"feature_version", "factor_refs"}
    }
    body.update(
        id="alpha158",
        factor_ids=list(registry.ALPHA158_NAMES),
        expressions=[f"$close+{i}" for i in range(158)],
        native_expressions_before_field_alias=[f"$close+{i}" for i in range(158)],
        input_field_aliases={"$vwap": "$alpha_vwap"},
        legacy_semantic_change=False,
        required_fields=["close"],
    )
    version = digest(body)
    alpha = {
        **body,
        "feature_version": version,
        "factor_refs": [
            {
                "factor_id": "qtrade.qlib-core.alpha158." + name,
                "factor_version": version,
                "definition_sha256": digest({"definition": body, "name": name, "expression": expr}),
            }
            for name, expr in zip(body["factor_ids"], body["expressions"], strict=True)
        ],
    }
    definitions = {"native9": native, "alpha158": alpha}
    monkeypatch.setattr(features, "descriptor", lambda name: definitions[name])
    spec = selection(
        [{"set": "alpha158", "name": "ROC20"}, {"set": "native9", "name": "momentum20"}]
    )
    assert registry.resolve_prepared_metadata(spec, definitions) == registry.resolve(
        spec, definitions
    )
    changed = deepcopy(definitions)
    changed["alpha158"]["expressions"][15] = "$close+999"
    with pytest.raises(ValueError, match="PREPARED_METADATA"):
        registry.resolve_prepared_metadata(spec, changed)
    changed = deepcopy(definitions)
    changed["alpha158"]["factor_refs"].reverse()
    with pytest.raises(ValueError, match="PREPARED_METADATA_DIGEST"):
        registry.resolve_prepared_metadata(spec, changed)
    changed = deepcopy(definitions)
    changed["alpha158"]["factor_ids"].reverse()
    with pytest.raises(ValueError, match="PREPARED_METADATA"):
        registry.resolve_prepared_metadata(spec, changed)
    # Production runtime still rejects that synthetic descriptor without its
    # fixture override: the real loader's expressions must match independently.


@pytest.mark.parametrize(
    "recipe,code",
    [
        ([], "RECIPE_SIZE"),
        ([{"set": "legacy9", "name": "momentum20"}], "UNKNOWN_COLUMN"),
        ([{"set": "alpha158", "name": "Ref($close,-1)"}], "UNKNOWN_COLUMN"),
        ([{"set": "alpha158", "name": "ROC20", "path": "/external"}], "RECIPE_FIELDS"),
        ([{"set": "alpha158", "name": "ROC20"}] * 2, "DUPLICATE_COLUMN"),
        ([{"set": ["alpha158"], "name": "ROC20"}], "UNKNOWN_COLUMN"),
    ],
)
def test_recipe_grammar_is_closed_and_has_no_arbitrary_expression_or_module(recipe, code):
    with pytest.raises(ValueError, match=code):
        registry.validate_recipe(recipe)


def test_original_interfaces_are_preserved_and_composition_cannot_masquerade_as_full_alpha():
    for name in ("legacy9", "native9"):
        spec = {"feature_set_id": name, "factor_ids": ["lowvol20", "momentum20"]}
        assert registry.validate_feature_selection(spec) == spec
    alpha = {"feature_set_id": "alpha158", "factor_ids": ["Alpha158"]}
    assert registry.validate_feature_selection(alpha) == alpha
    with pytest.raises(ValueError, match="FEATURE_SET"):
        registry.validate_feature_selection({**alpha, "feature_recipe": []})
    spec = selection([{"set": "alpha158", "name": "ROC20"}])
    assert (
        registry.validate_feature_selection({**spec, "future_label_option": "preserved"})[
            "future_label_option"
        ]
        == "preserved"
    )
    with pytest.raises(ValueError, match="ORDERED_QUALIFIED_COLUMNS"):
        registry.validate_feature_selection({**spec, "factor_ids": ["ROC20"]})


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    # Synthetic metadata lets API-Python validate physical projection without
    # pretending to have evaluated native Qlib expressions in this fixture.
    native = features.descriptor("native9")
    alpha = {
        "id": "alpha158",
        "factor_ids": list(registry.ALPHA158_NAMES),
        "expressions": [f"$close+{i}" for i in range(158)],
        "required_fields": ["close"],
        "feature_version": "a" * 64,
        "factor_refs": [
            {
                "factor_id": "fixture." + name,
                "factor_version": "a" * 64,
                "definition_sha256": digest(name),
            }
            for name in registry.ALPHA158_NAMES
        ],
    }
    monkeypatch.setattr(
        features, "descriptor", lambda name: deepcopy({"native9": native, "alpha158": alpha}[name])
    )
    index = pd.MultiIndex.from_product(
        [
            pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2025-01-02", "2026-01-05"]),
            ["SH600000", "SH600004"],
        ],
        names=["datetime", "instrument"],
    )
    root = tmp_path / "prepared"
    (root / "features").mkdir(parents=True)
    definitions, files, tables = {}, {}, {}
    for name, definition in (("native9", native), ("alpha158", alpha)):
        values = np.arange(len(index) * len(definition["factor_ids"]), dtype=float).reshape(
            len(index), len(definition["factor_ids"])
        )
        frame = pd.DataFrame(values, index=index, columns=definition["factor_ids"])
        frame.iloc[-1, 0] = np.nan
        path = root / "features" / (name + ".parquet")
        frame.to_parquet(path)
        relative = path.relative_to(root).as_posix()
        files[relative] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        definitions[name] = {**definition, "path": relative}
        tables[name] = frame
    return root, {"feature_sets": definitions, "files": files}, tables


def test_projection_preserves_order_values_nan_and_original_refs_without_writing(prepared):
    root, receipt, tables = prepared
    recipe = [{"set": "alpha158", "name": "ROC20"}, {"set": "native9", "name": "momentum20"}]
    before = {str(p): file_hash(p) for p in root.rglob("*.parquet")}
    projected = registry.project(root, receipt, selection(recipe))
    pd.testing.assert_series_equal(
        projected["factors"].iloc[:, 0], tables["alpha158"]["ROC20"], check_names=False
    )
    pd.testing.assert_series_equal(
        projected["factors"].iloc[:, 1], tables["native9"]["momentum20"], check_names=False
    )
    assert projected["factors"].columns.tolist() == ["alpha158.ROC20", "native9.momentum20"]
    assert projected["factors"].iloc[-1, 1] is np.nan or pd.isna(projected["factors"].iloc[-1, 1])
    assert projected["factor_refs"][0] == receipt["feature_sets"]["alpha158"]["factor_refs"][15]
    assert projected["feature_values_sha256"] == digest(projected["feature_binding"])
    assert {str(p): file_hash(p) for p in root.rglob("*.parquet")} == before
    reversed_order = registry.project(root, receipt, selection(recipe[::-1]))
    assert reversed_order["feature_values_sha256"] != projected["feature_values_sha256"]


def test_projection_reads_only_recipe_columns_with_full_read_value_and_binding_parity(
    prepared, monkeypatch
):
    root, receipt, tables = prepared
    alpha = tables["alpha158"].copy()
    alpha["KMID"] = alpha["KMID"].astype("float32")
    path = root / "features/alpha158.parquet"
    alpha.to_parquet(path)
    receipt["files"]["features/alpha158.parquet"] = {
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
    }
    recipe = [
        {"set": "alpha158", "name": "ROC60"},
        {"set": "native9", "name": "momentum20"},
        {"set": "alpha158", "name": "KMID"},
    ]
    expected = pd.concat(
        [alpha["ROC60"].rename("alpha158.ROC60"),
         tables["native9"]["momentum20"].rename("native9.momentum20"),
         alpha["KMID"].rename("alpha158.KMID")], axis=1
    )
    calls = []
    original_read = pd.read_parquet

    def read_selected(path, **kwargs):
        calls.append((path.name, kwargs.get("columns")))
        return original_read(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_selected)
    projected = registry.project(root, receipt, selection(recipe))
    pd.testing.assert_frame_equal(projected["factors"], expected)
    assert calls == [("alpha158.parquet", ["ROC60", "KMID"]),
                     ("native9.parquet", ["momentum20"])]
    expected_binding = {
        "schema_version": registry.SCHEMA,
        "feature_version": projected["feature_definition"]["feature_version"],
        "factor_ids": [row["set"] + "." + row["name"] for row in recipe],
        "source_tables": {
            parent: {"path": "features/" + parent + ".parquet",
                     **receipt["files"]["features/" + parent + ".parquet"]}
            for parent in ("alpha158", "native9")
        },
        "digest_kind": "ORDERED_RECIPE_AND_PHYSICAL_PARENT_TABLES_NOT_PARQUET_BYTES",
    }
    assert projected["feature_binding"] == expected_binding
    assert projected["feature_values_sha256"] == digest(expected_binding)


@pytest.mark.parametrize("mutation", ["unselected_name", "unselected_order", "column_metadata", "index_metadata"])
def test_projection_rejects_unselected_parent_schema_or_pandas_metadata_drift(prepared, mutation):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    root, receipt, tables = prepared
    path = root / "features/alpha158.parquet"
    frame = tables["alpha158"]
    if mutation == "unselected_name":
        frame = frame.rename(columns={"KMID": "UNREGISTERED"})
    if mutation == "unselected_order":
        names = frame.columns.tolist()
        frame = frame[[names[1], names[0], *names[2:]]]
    table = pa.Table.from_pandas(frame)
    if mutation in {"column_metadata", "index_metadata"}:
        metadata = dict(table.schema.metadata)
        pandas_metadata = json.loads(metadata[b"pandas"])
        column = 0 if mutation == "column_metadata" else -2
        pandas_metadata["columns"][column]["name"] = "WRONG_METADATA_NAME"
        metadata[b"pandas"] = json.dumps(pandas_metadata).encode()
        table = table.replace_schema_metadata(metadata)
    pq.write_table(table, path)
    receipt["files"]["features/alpha158.parquet"] = {
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
    }
    with pytest.raises(ValueError, match="PREPARED_TABLE_GRID"):
        registry.project(root, receipt, selection([{"set": "alpha158", "name": "ROC20"}]))


def test_physical_tamper_missing_dependency_and_definition_drift_reject(prepared):
    root, receipt, _ = prepared
    spec = selection([{"set": "alpha158", "name": "ROC20"}])
    with pytest.raises(ValueError, match="DEPENDENCY_NOT_PREPARED"):
        registry.resolve(spec, {})
    changed = deepcopy(receipt)
    changed["feature_sets"]["alpha158"]["expressions"][15] = "Ref($close,-1)"
    with pytest.raises(ValueError, match="PREPARED_DEFINITION_CHANGED"):
        registry.project(root, changed, spec)
    with (root / "features/alpha158.parquet").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="PREPARED_TABLE_BYTES"):
        registry.project(root, receipt, spec)


def test_cross_table_missing_row_is_rejected_instead_of_reindexing(prepared):
    root, receipt, tables = prepared
    path = root / "features/alpha158.parquet"
    tables["alpha158"].iloc[1:].to_parquet(path)
    receipt["files"]["features/alpha158.parquet"] = {
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
    }
    recipe = [{"set": "native9", "name": "momentum20"}, {"set": "alpha158", "name": "ROC20"}]
    with pytest.raises(ValueError, match="DEPENDENCY_GRID_MISMATCH"):
        registry.project(root, receipt, selection(recipe))


def test_same_native_expression_is_not_silently_duplicated(prepared, monkeypatch):
    root, receipt, _ = prepared
    native = features.descriptor("native9")
    alpha = features.descriptor("alpha158")
    alpha["expressions"][15] = native["expressions"][0]
    receipt["feature_sets"]["alpha158"].update(alpha)
    monkeypatch.setattr(
        features, "descriptor", lambda name: {"native9": native, "alpha158": alpha}[name]
    )
    spec = selection(
        [{"set": "native9", "name": "momentum20"}, {"set": "alpha158", "name": "ROC20"}]
    )
    with pytest.raises(ValueError, match="DUPLICATE_UNDERLYING_EXPRESSION"):
        registry.project(root, receipt, spec)


def test_native_loader_column_metadata_matches_fixed097_registry():
    pytest.importorskip("qlib")
    assert features.descriptor("alpha158")["factor_ids"] == list(registry.ALPHA158_NAMES)


def test_actual_data_loader_consumes_composed_projection_and_keeps_purge_masks(
    prepared, monkeypatch
):
    root, receipt, tables = prepared
    (root / "inputs").mkdir()
    index = tables["native9"].index
    labels = pd.Series([0.1] * 8 + [np.nan] * 2, index=index)
    endpoint = pd.Series(
        pd.to_datetime(
            [
                "2024-01-03",
                "2024-01-03",
                "2024-01-04",
                "2024-01-04",
                "2024-01-05",
                "2024-01-05",
                "2025-01-03",
                "2025-01-03",
                None,
                None,
            ]
        ),
        index=index,
    )
    pd.DataFrame(
        {
            "label": labels,
            "label_endpoint": endpoint,
            "score_eligible": True,
            "train_eligible": True,
            "learning_eligible": True,
        },
        index=index,
    ).to_parquet(root / "inputs/eligibility-labels.parquet")
    pd.DataFrame({"candidate": True}, index=index).to_parquet(
        root / "inputs/execution-status.parquet"
    )
    pd.DataFrame({"$close": 1.0}, index=index).to_parquet(root / "quotes.parquet")
    receipt.update(
        dataset={"dataset_id": "fixture", "contract_sha256": "a" * 64},
        instruments=["SH600000", "SH600004"],
        calendar=sorted(set(index.get_level_values("datetime").strftime("%Y-%m-%d"))),
        scope={
            "decision_sessions": sorted(
                set(index.get_level_values("datetime").strftime("%Y-%m-%d"))
            )
        },
        provider_path="inputs/provider",
        strategy_close_units="NORMALIZED",
        market_benchmark=None,
        preparation_id="pinned-fixture",
    )
    segments = {
        "train": ["2024-01-02", "2024-01-04"],
        "valid": ["2025-01-02", "2025-01-02"],
        "test": ["2026-01-05", "2026-01-05"],
    }
    spec = {
        **selection(
            [{"set": "alpha158", "name": "ROC20"}, {"set": "native9", "name": "momentum20"}]
        ),
        "dataset_id": "fixture",
        "dataset_contract_sha256": "a" * 64,
        "segments": segments,
    }
    monkeypatch.setattr(data, "preparation_root", lambda _path: root)
    monkeypatch.setattr(data, "verify_preparation", lambda *args, **kwargs: receipt)
    bundle = data.load_bundle(root / "accepted-parent", root, spec)
    assert bundle["feature_values_path"] is None  # A composition digest is not a fake file pin.
    assert bundle["feature_values_sha256"] == digest(bundle["feature_binding"])
    views = data.prepare_views(bundle, spec)
    assert len(views["fit_frame"]) == 4  # Jan4 endpoints mature after the declared train end.
    assert len(views["score_index"]) == 10  # Final-day future labels do not filter inference.
    pd.testing.assert_series_equal(bundle["labels"], labels.rename("label"))
    assert bundle["factors"].columns.tolist() == spec["factor_ids"]


def test_composed_task_spec_compiles_closed_native_recipe_and_keeps_processor_optional():
    recipe = [{"set": "native9", "name": "momentum20"}, {"set": "alpha158", "name": "ROC20"}]
    spec = {
        **selection(recipe),
        "dataset_id": "fixture",
        "model_id": "ridge",
        "segments": {
            "train": ["2024-01-02", "2024-12-31"],
            "valid": ["2025-01-02", "2025-12-31"],
            "test": ["2026-01-05", "2026-10-29"],
        },
        "policy_ids": ["topk_dropout"],
        "portfolio_segments": ["test"],
        "costs": {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5},
        "model_mode": "FIT_NEW",
        "frozen_model_id": None,
    }
    normalized = runner.validate_selection(spec)
    assert "processor_recipe_id" not in normalized
    task = runner.compile_task(Path("/data"), Path("/prepared"), normalized, Path("/run"), "a" * 40)
    assert task["dataset"]["kwargs"]["spec"]["feature_recipe"] == recipe
    assert registry.dependencies(spec) == ["native9", "alpha158"]
    assert len(library_factors.ALIASES) == 9
