"""Run the P4 close consumer with one Linux writer under the service manager."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--protected-root", type=Path, action="append", required=True,
                        help="absolute path to an existing runtime root that must stay isolated")
    args = parser.parse_args()
    import fcntl

    source = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / "src"), str(source)]
    raw = json.loads(args.config.read_text(encoding="utf-8-sig"))
    from scripts.run_personal_worker import isolate_environment

    runtime = Path(raw["p4_root"]) / "dependency-runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    read_only = [str(source), str(Path(raw["source_daily_root"]).parent),
                 str(Path(raw["model"]["root"])),
                 str(Path(raw["benchmark_result"]["path"]).parent)]
    read_only.extend(raw[key]["root"] for key in ("corporate_actions", "regulatory_risk")
                     if key in raw)
    isolate_environment(
        {"runtime_root": str(runtime), "read_only_roots": read_only,
         "protected_roots": [str(path) for path in args.protected_root]}, source)
    os.environ.update(LIVE_TRADING_ENABLED="false", OMP_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
    from qtrade.research.personal_p4_daily import load_config, tick

    config = load_config(args.config)
    root = Path(config["runtime_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "writer.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        while True:
            result = tick(config)
            changed = {key: value for key, value in result.items() if key != "observed_at"}
            if changed != previous or args.once:
                print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
                previous = changed
            if args.once:
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
