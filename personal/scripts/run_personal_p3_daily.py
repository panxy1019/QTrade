"""Run bounded real-close P3 daily ticks, once or under a service manager."""

from __future__ import annotations

import argparse
import json
import time

from qtrade.research.personal_p3_daily import load_config, tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval-seconds", type=int, choices=(60, 300), default=60)
    args = parser.parse_args()
    config = load_config(args.config)
    previous = None
    while True:
        result = tick(config)
        changed = {key: value for key, value in result.items() if key != "observed_at"}
        if changed != previous or args.once:
            print(json.dumps(result, sort_keys=True, ensure_ascii=False), flush=True)
            previous = changed
        if args.once:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
