from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import library_benchmark as benchmark
from qtrade.research.workflow import digest


def test_purge_removes_cross_segment_label_without_dropping_prediction_day() -> None:
    contract = {
        "calendar": ["2025-12-29", "2025-12-30", "2025-12-31", "2026-01-05"],
        "sessions": ["2025-12-29", "2025-12-30", "2025-12-31"],
        "segments": [{"name": "valid", "start": "2025-12-29", "end": "2025-12-31"}],
    }
    assert benchmark.purged_range(contract, "valid") == ("2025-12-29", "2025-12-30")
    rows = benchmark.schedule(contract, "valid")
    assert [x["execution_session"] for x in rows] == ["2025-12-30", "2025-12-31", "2026-01-05"]
    assert rows[-1]["session"] == "2025-12-31"
    assert rows[-1]["execution_at"] == "2026-01-05T09:30:00+08:00"


def test_label_precision_is_frozen_and_missing_is_not_zero() -> None:
    expected = benchmark._normalized_label(Decimal("3"), Decimal("3.01"))
    with localcontext() as context:
        context.prec = 3
        assert benchmark._normalized_label(Decimal("3"), Decimal("3.01")) == expected
    assert expected == pytest.approx(1 / 300)
    assert math.isnan(benchmark._normalized_label(None, Decimal("3")))


def test_resealed_manifest_cannot_substitute_data_under_same_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = {"labels.parquet": {"bytes": 5, "sha256": "a" * 64}}
    contract = {
        "benchmark_id": "b" * 64,
        "data_identity": digest({"files": original, "feature_chunks": []}),
    }
    benchmark._write(tmp_path / "contract.json", contract)
    monkeypatch.setattr(benchmark, "read_contract", lambda *args, **kwargs: contract)
    changed = {"labels.parquet": {"bytes": 5, "sha256": "c" * 64}}
    benchmark._write(
        tmp_path / "manifest.json",
        signed(
            {
                **AUTHORITY,
                "benchmark_id": contract["benchmark_id"],
                "contract_file_sha256": benchmark.file_hash(tmp_path / "contract.json"),
                "files": changed,
                "feature_chunks": [],
            }
        ),
    )
    with pytest.raises(ValueError, match="CONTRACT_BINDS_ACTUAL_DATA_BYTES"):
        benchmark._manifest(tmp_path)


def test_changed_provider_bytes_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = tmp_path / "provider/features"
    provider.mkdir(parents=True)
    quote = provider / "close.bin"
    quote.write_bytes(b"original")
    benchmark._write(
        tmp_path / "preparation.json",
        {
            "provider_files": {"provider/features/close.bin": benchmark.file_hash(quote)},
        },
    )
    monkeypatch.setattr(benchmark, "read_contract", lambda *args, **kwargs: {})
    monkeypatch.setattr(benchmark, "_manifest", lambda *args: ({}, {"files": {}}))
    quote.write_bytes(b"changed")
    with pytest.raises(ValueError, match="BOUND_PROVIDER_CHANGED"):
        benchmark.verify_bundle(tmp_path)


def test_actual_native_two_fresh_physical_shards_and_combined200_grid(tmp_path, monkeypatch):
    """Synthetic provider; actual Qlib expressions in two separate native children."""
    pytest.importorskip("qlib", reason="native engineering shards require original Qlib runtime")
    import numpy as np
    import pandas as pd

    import qtrade

    contract = contract_fixture()
    benchmark._write(tmp_path / "engineering-contract.json", contract)
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir()
    days = contract["calendar"]
    (provider / "calendars/day.txt").write_text("\n".join(days) + "\n")
    for name in ["all.txt", "workflow_supported.txt"]:
        (provider / "instruments" / name).write_text(
            "".join(f"{code}\t{days[0]}\t{days[-1]}\n" for code in contract["instruments"])
        )
    for i, code in enumerate(contract["instruments"]):
        folder = provider / "features" / code.lower()
        folder.mkdir(parents=True)
        price = (
            10 + i * 0.03 + np.arange(len(days)) * 0.005 + np.sin(np.arange(len(days)) / 5) * 0.02
        )
        for field in ["open", "high", "low", "close", "vwap", "volume"]:
            values = price if field != "volume" else np.full(len(days), 100000 + i)
            np.asarray([0.0, *values], dtype="<f4").tofile(folder / (field + ".day.bin"))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", LIVE_TRADING_ENABLED="false")
    env["PYTHONPATH"] = str(Path(qtrade.__file__).resolve().parents[1])
    for shard in [0, 1]:
        script = f"""
import json
from pathlib import Path
import qtrade.research
qtrade.research.__path__.insert(0,{str(Path(benchmark.__file__).parent)!r})
from qtrade.research import library_benchmark as b
root=Path({str(tmp_path)!r})
contract=json.loads((root/'engineering-contract.json').read_text())
# Only the input reader is the labelled engineering boundary.
b.read_contract=lambda *a,**k:contract
row=b.materialize_chunk(root,0,shard_index={shard})
assert row['rows']==3200 and len(row['instruments'])==100
assert row['dependency_symbol_sessions']<=9200
print(row['sha256'])
"""
        child = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert child.returncode == 0, child.stderr[-4000:]
    original = benchmark.materialization_plan
    monkeypatch.setattr(benchmark, "materialization_plan", lambda value: original(value)[:2])
    chunks = benchmark._combine_expanded_chunks(tmp_path, contract)
    assert len(chunks) == 1 and chunks[0]["rows"] == 6400
    actual = pd.read_parquet(tmp_path / chunks[0]["path"])
    assert actual.shape == (6400, 158) and actual.index.is_unique


def contract_fixture(count=200):
    import pandas as pd

    sessions = []
    for row, size in zip(benchmark.SEGMENTS, [242, 243, 193], strict=True):
        days = pd.bdate_range(row["start"], row["end"]).strftime("%Y-%m-%d").tolist()
        sessions.extend([*days[: size - 1], row["end"]])
    warm = pd.bdate_range(end=pd.Timestamp(sessions[0]) - pd.Timedelta(days=1), periods=60)
    after = str((pd.Timestamp(sessions[-1]) + pd.offsets.BDay()).date())
    body = {
        **AUTHORITY,
        "schema_version": benchmark.EXPANDED_SCHEMA if count == 200 else benchmark.SCHEMA,
        "data_binding": {"data_version_id": benchmark.VERSION},
        "segments": benchmark.SEGMENTS,
        "portfolio": benchmark.PORTFOLIO,
        "execution": benchmark.EXECUTION,
        "instruments": SCOPE200_SYMBOLS[:count],
        "sessions": sessions,
        "calendar": [*warm.strftime("%Y-%m-%d"), *sessions, after],
        "provider": "provider",
        "warmup_sessions": 61,
        "label": {
            "formula": "close[t+1]/close[t]-1",
            "horizon_sessions": 1,
            "basis": "NORMALIZED_PARQUET_FLOAT64",
            "purge": "ENDPOINT_WITHIN_SEGMENT",
        },
    }
    if count == 200:
        body.update(
            scope=dict(benchmark.EXPANDED_SCOPE),
            materialization=dict(benchmark.EXPANDED_MATERIALIZATION),
        )
    return signed({**body, "benchmark_id": digest(body)})


@pytest.mark.parametrize("count,logical,physical", [(100, 11, 11), (200, 22, 44)])
def test_scope_plan_preserves_original_caps_and_exact_disjoint_grid(
    tmp_path, count, logical, physical
):
    contract = contract_fixture(count)
    benchmark._write(tmp_path / "preparation-contract.json", contract)
    assert benchmark.read_contract(tmp_path, _preparation=True) == contract
    scope = benchmark.scope_parameters(contract)
    plan = benchmark.materialization_plan(contract)
    assert len(plan) == physical
    assert len({row["index"] for row in plan}) == logical
    assert scope["candidate_rows"] == count * 678
    assert (
        sum(
            len(row["instruments"])
            * len([day for day in contract["sessions"] if row["start"] <= day <= row["end"]])
            for row in plan
        )
        == count * 678
    )
    assert all(len(row["instruments"]) <= 100 for row in plan)
    assert scope["max_dependency_symbol_sessions"] == 12400
    if count == 100:
        assert "scope" not in contract and "materialization" not in contract
        assert scope["chunk_sessions"] == 64 and all(row["shard_index"] is None for row in plan)
    else:
        assert scope["chunk_sessions"] == 32
        assert plan[0]["instruments"] == SCOPE200_SYMBOLS[:100]
        assert plan[1]["instruments"] == SCOPE200_SYMBOLS[100:]
        assert plan[0]["start"] == plan[1]["start"]
        assert plan[0]["end"] == plan[1]["end"]


@pytest.mark.parametrize("fault", ["wrong-universe", "v1-as-200", "larger-shard", "future-window"])
def test_scope_drift_is_rejected(fault):
    contract = contract_fixture()
    if fault == "wrong-universe":
        contract["instruments"][-1] = "SZ999999"
    elif fault == "v1-as-200":
        contract["schema_version"] = benchmark.SCHEMA
    else:
        contract["materialization"][
            "shard_instruments" if fault == "larger-shard" else "max_feature_lookback_sessions"
        ] += 1
    with pytest.raises(ValueError):
        benchmark.scope_parameters(contract)


def test_expanded_chunk_requires_explicit_physical_shard_before_native_call(tmp_path, monkeypatch):
    contract = contract_fixture()
    monkeypatch.setattr(benchmark, "read_contract", lambda *a, **k: contract)
    with pytest.raises(ValueError, match="EXPLICIT_PHYSICAL_SHARD"):
        benchmark.materialize_chunk(tmp_path, 0)
    with pytest.raises(ValueError, match="EXPLICIT_PHYSICAL_SHARD"):
        benchmark.materialize_chunk(tmp_path, 0, shard_index=True)
    with pytest.raises(ValueError, match="CHUNK_INDEX"):
        benchmark.materialize_chunk(tmp_path, 22, shard_index=0)


def test_orchestration_dispatches_every_physical_shard_once(tmp_path, monkeypatch):
    contract = contract_fixture()
    monkeypatch.setattr(benchmark, "prepare_bundle", lambda **k: contract)
    calls = []

    def child(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=b"physical-child", stderr=b"")

    monkeypatch.setattr(benchmark.subprocess, "run", child)
    monkeypatch.setattr(benchmark, "finish_bundle", lambda root: {"candidate_rows": 135600})
    assert benchmark.materialize_bundle(output_root=tmp_path)["candidate_rows"] == 135600
    assert len(calls) == 44
    assert (
        len(
            {
                (argv[argv.index("--index") + 1], argv[argv.index("--shard-index") + 1])
                for argv in calls
            }
        )
        == 44
    )


def write_shards(root, contract, plan):
    import numpy as np
    import pandas as pd

    names = ["F" + str(i) for i in range(158)]
    for task in plan:
        days = [day for day in contract["sessions"] if task["start"] <= day <= task["end"]]
        grid = pd.MultiIndex.from_product(
            [pd.to_datetime(days), task["instruments"]], names=["datetime", "instrument"]
        )
        frame = pd.DataFrame(
            np.full((len(grid), 158), task["shard_index"] + 1, dtype="float32"),
            index=grid,
            columns=names,
        )
        path = root / task["path"]
        path.parent.mkdir(exist_ok=True)
        frame.to_parquet(path)
        benchmark._write(
            path.with_suffix(".json"),
            {
                **task,
                "rows": len(frame),
                "nonfinite_cells": 0,
                "nan_cells": 0,
                "positive_inf_cells": 0,
                "negative_inf_cells": 0,
                "dependency_symbol_sessions": len(task["instruments"]) * (len(days) + 60),
                "fields": ["$close"] * 158,
                "names": names,
                "extended_windows": [[60, 0]] * 158,
                "native_sources": {"synthetic": "a" * 64},
                **benchmark._entry(path),
            },
        )


def test_full_expanded_shard_combine_and_bound_labels_history_and_quality(tmp_path):
    import numpy as np
    import pandas as pd

    contract = contract_fixture()
    plan = benchmark.materialization_plan(contract)
    write_shards(tmp_path, contract, plan)
    chunks = benchmark._combine_expanded_chunks(tmp_path, contract)
    assert len(chunks) == 22 and sum(row["rows"] for row in chunks) == 135600
    grid = benchmark._grid(contract)
    pd.DataFrame({"label": np.zeros(len(grid), dtype="float64")}, index=grid).to_parquet(
        tmp_path / "labels.parquet"
    )
    quality = pd.Series(True, index=grid, name="eligible")
    quality.iloc[0] = False
    quality.to_frame().to_parquet(tmp_path / "eligibility.parquet")
    history = benchmark._history_grid(contract)
    pd.DataFrame(
        {"close": 1.0, "available_at": None, "observed_at": None}, index=history
    ).to_parquet(tmp_path / "raw-closes.parquet")
    pd.DataFrame(
        1.0, index=benchmark._history_grid(contract, quotes=True), columns=benchmark.QUOTE_FIELDS
    ).to_parquet(tmp_path / "quotes.parquet")
    inventory = {
        p.relative_to(tmp_path).as_posix(): benchmark._entry(p)
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    body = {k: v for k, v in contract.items() if k not in {"benchmark_id", "evidence_sha256"}}
    body["data_identity"] = digest({"files": inventory, "feature_chunks": chunks})
    contract = signed({**body, "benchmark_id": digest(body)})
    benchmark._write(tmp_path / "contract.json", contract)
    benchmark._write(
        tmp_path / "manifest.json",
        signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.library-benchmark-data.v2",
                "benchmark_id": contract["benchmark_id"],
                "contract_file_sha256": benchmark.file_hash(tmp_path / "contract.json"),
                "files": inventory,
                "feature_chunks": chunks,
                "candidate_rows": 135600,
                "eligible_rows": 135599,
            }
        ),
    )
    assert benchmark.load_features(tmp_path).shape == (135600, 158)
    assert len(benchmark.load_labels(tmp_path)) == 135600
    assert benchmark.load_eligibility(tmp_path).sum() == 135599
    assert (
        len(benchmark.load_raw_closes(tmp_path)) == len(benchmark.load_quotes(tmp_path)) == 147800
    )
    first = tmp_path / plan[0]["path"]
    first.write_bytes(first.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="DATA_PHYSICAL_HASH"):
        benchmark.load_features(tmp_path)


@pytest.mark.parametrize("fault", ["grid", "recipe", "hash", "dependency"])
def test_combiner_refuses_resealed_shard_faults(tmp_path, monkeypatch, fault):
    import pandas as pd

    contract = contract_fixture()
    plan = benchmark.materialization_plan(contract)[:2]
    write_shards(tmp_path, contract, plan)
    path = tmp_path / plan[0]["path"]
    record = json.loads(path.with_suffix(".json").read_text())
    if fault == "grid":
        pd.read_parquet(path).iloc[1:].to_parquet(path)
        record.update(benchmark._entry(path))
        record["rows"] -= 1
    elif fault == "recipe":
        record["extended_windows"][0][1] = 1
    elif fault == "hash":
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        record["dependency_symbol_sessions"] += 1
    path.with_suffix(".json").write_text(json.dumps(record))
    monkeypatch.setattr(benchmark, "materialization_plan", lambda _: plan)
    with pytest.raises(ValueError):
        benchmark._combine_expanded_chunks(tmp_path, contract)


def test_model_decode_scope_is_authenticated_and_v1_default_not_widened(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd

    from qtrade.research import library_models as models

    monkeypatch.setattr(models, "_benchmark", lambda: benchmark)
    assert models._candidate_rows(contract_fixture(100)) == 67800
    assert models._candidate_rows(contract_fixture(200)) == 135600
    invalid = contract_fixture(200)
    invalid["materialization"]["chunk_sessions"] = 64
    with pytest.raises(ValueError):
        models._candidate_rows(invalid)
    grid = benchmark._grid(contract_fixture())
    pd.Series(np.zeros(len(grid)), index=grid, name="score").to_frame().to_parquet(
        tmp_path / "scores.parquet"
    )
    with pytest.raises(ValueError, match="SCORE_DECODE_BUDGET"):
        models._scores(tmp_path)
    assert (
        len(models._scores(tmp_path, max_rows=models._candidate_rows(contract_fixture()))) == 135600
    )


# Fixed ordered universe from the independently pinned original 795-name archive.
SCOPE200_SYMBOLS = [
    "SH600000",
    "SH600010",
    "SH600011",
    "SH600015",
    "SH600016",
    "SH600018",
    "SH600019",
    "SH600023",
    "SH600025",
    "SH600026",
    "SH600028",
    "SH600030",
    "SH600031",
    "SH600032",
    "SH600036",
    "SH600048",
    "SH600050",
    "SH600059",
    "SH600066",
    "SH600072",
    "SH600089",
    "SH600096",
    "SH600103",
    "SH600104",
    "SH600105",
    "SH600108",
    "SH600110",
    "SH600111",
    "SH600115",
    "SH600118",
    "SH600121",
    "SH600127",
    "SH600141",
    "SH600143",
    "SH600152",
    "SH600160",
    "SH600162",
    "SH600166",
    "SH600170",
    "SH600172",
    "SH600176",
    "SH600183",
    "SH600184",
    "SH600186",
    "SH600188",
    "SH600196",
    "SH600206",
    "SH600219",
    "SH600226",
    "SH600227",
    "SH600233",
    "SH600237",
    "SH600241",
    "SH600246",
    "SH600256",
    "SH600259",
    "SH600267",
    "SH600276",
    "SH600298",
    "SH600309",
    "SH600310",
    "SH600312",
    "SH600316",
    "SH600330",
    "SH600338",
    "SH600343",
    "SH600345",
    "SH600346",
    "SH600352",
    "SH600353",
    "SH600354",
    "SH600362",
    "SH600367",
    "SH600371",
    "SH600378",
    "SH600391",
    "SH600392",
    "SH600397",
    "SH600400",
    "SH600403",
    "SH600406",
    "SH600408",
    "SH600410",
    "SH600415",
    "SH600418",
    "SH600426",
    "SH600436",
    "SH600460",
    "SH600487",
    "SH600488",
    "SH600489",
    "SH600497",
    "SH600498",
    "SH600519",
    "SH600521",
    "SH600522",
    "SH600531",
    "SH600536",
    "SH600547",
    "SH600549",
    "SH600556",
    "SH600562",
    "SH600563",
    "SH600570",
    "SH600577",
    "SH600580",
    "SH600585",
    "SH600588",
    "SH600595",
    "SH600596",
    "SH600598",
    "SH600601",
    "SH600613",
    "SH600629",
    "SH600637",
    "SH600660",
    "SH600664",
    "SH600667",
    "SH600674",
    "SH600685",
    "SH600690",
    "SH600693",
    "SH600699",
    "SH600703",
    "SH600707",
    "SH600722",
    "SH600732",
    "SH600737",
    "SH600741",
    "SH600760",
    "SH600795",
    "SH600802",
    "SH600809",
    "SH600812",
    "SH600865",
    "SH600869",
    "SH600875",
    "SH600879",
    "SH600884",
    "SH600885",
    "SH600886",
    "SH600887",
    "SH600888",
    "SH600893",
    "SH600895",
    "SH600900",
    "SH600905",
    "SH600909",
    "SH600919",
    "SH600926",
    "SH600961",
    "SH600967",
    "SH600977",
    "SH600986",
    "SH600989",
    "SH600999",
    "SH601001",
    "SH601006",
    "SH601009",
    "SH601012",
    "SH601058",
    "SH601066",
    "SH601069",
    "SH601077",
    "SH601086",
    "SH601099",
    "SH601100",
    "SH601108",
    "SH601111",
    "SH601117",
    "SH601118",
    "SH601126",
    "SH601127",
    "SH601128",
    "SH601138",
    "SH601162",
    "SH601166",
    "SH601168",
    "SH601169",
    "SH601179",
    "SH601208",
    "SH601212",
    "SH601218",
    "SH601225",
    "SH601229",
    "SH601231",
    "SH601233",
    "SH601288",
    "SH601318",
    "SH601319",
    "SH601328",
    "SH601336",
    "SH601360",
    "SH601377",
    "SH601390",
    "SH601398",
    "SH601566",
    "SH601579",
    "SH601600",
    "SH601601",
]
