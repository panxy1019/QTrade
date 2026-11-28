"""Run the original P3 daily entry through the independent P08 source adapter."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from p3_freshness import pin, read, require, tick


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args, remaining = parser.parse_known_args()
    require(pin(args.plan) == args.plan_sha256, "P3_FRESHNESS_PLAN_PIN")
    plan = read(args.plan)
    require(plan["schema"] == "qtrade.p08-p3-freshness-source.v1", "P3_FRESHNESS_PLAN")
    for relative, expected in plan["candidate_pins"].items():
        require(pin(args.plan.parent / relative) == expected, "P3_FRESHNESS_SOURCE_PIN")
    source = Path(plan["original_source_root"])
    for relative, expected in plan["original_source_pins"].items():
        require(pin(source / relative) == expected, "P3_FROZEN_SOURCE_PIN")
    require(pin(plan["original_config"]) == plan["original_config_sha256"], "P3_CONFIG_PIN")
    config_args = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_args.add_argument("--config", type=Path, required=True)
    config, _ = config_args.parse_known_args(remaining)
    require(config.config.resolve() == Path(plan["original_config"]).resolve(), "P3_CONFIG_PATH")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source), str(source / "src"), str(plan["original_vendor_root"])]
    from scripts.run_personal_worker import isolate_environment

    runtime = args.plan.parent / "daily-dependency-runtime"
    runtime.mkdir(exist_ok=True)
    isolate_environment({"runtime_root": str(runtime),
                         "read_only_roots": plan["read_only_roots"],
                         "protected_roots": plan["protected_roots"]}, source)
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      NUMEXPR_NUM_THREADS="2", LIVE_TRADING_ENABLED="false")
    from qtrade.research import dynamic_pool, personal_p3_daily
    from scripts import run_personal_p3_daily

    run_personal_p3_daily.tick = lambda value: tick(value, plan, personal_p3_daily, dynamic_pool)
    sys.argv = [str(source / "scripts/run_personal_p3_daily.py"), *remaining]
    run_personal_p3_daily.main()


if __name__ == "__main__":
    main()
