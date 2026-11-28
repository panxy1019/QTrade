"""Refresh synthetic cross-language contract evidence; never performance data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qtrade.monitoring.data_freshness import AUTHORITY, signed  # noqa: E402
from qtrade.research.experiment_plan import freeze_experiment_plan  # noqa: E402
from qtrade.research.platform_catalog import (  # noqa: E402
    READ_ANNOTATIONS,
    build_platform_catalog,
)

factor = json.loads((ROOT / "tests/fixtures/factor_strategy_register_v1.json").read_bytes())
workflow = json.loads((ROOT / "web/src/test/fixtures/qlib-bound-workflow.json").read_bytes())
workflow = signed({**AUTHORITY, **{
    key: value for key, value in workflow.items()
    if key not in READ_ANNOTATIONS and key != "evidence_sha256"
}})
catalog = build_platform_catalog(factor_catalog=factor["catalog"], workflow_catalog=workflow)
value = {
    "notes": "SYNTHETIC CONTRACT TEST DATA ONLY. Python builders consume existing test "
             "fixtures; these are not actual experiment or performance observations.",
    "platform": signed({**AUTHORITY, "schema_version": "qtrade.research-platform.v1",
                        "catalog": catalog}),
    "previews": [signed({
        **AUTHORITY, "schema_version": "qtrade.research-platform-plan-preview.v1",
        "catalog_sha256": catalog["catalog_sha256"],
        "plan": freeze_experiment_plan(spec, catalog),
    }) for spec in catalog["plan_defaults"]],
}
target = ROOT / "web/src/test/fixtures/research-platform.json"
target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Generated {len(value['previews'])} synthetic plans in {target}")
