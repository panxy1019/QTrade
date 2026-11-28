"""Refresh the independent H5 report after scheduled closes and keep distinct evidence."""
import argparse
from datetime import datetime, time, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from capture_persistence import publish, single_writer
from screen_persistence import PROTOCOL_SHA, SH, read_pin, schedule


def next_read(now, first_endpoint):
    local = now.astimezone(SH)
    day = max(local.date(), datetime.fromisoformat(first_endpoint).date())
    while True:
        if day.weekday() < 5:
            for hour in (17, 20, 23):
                scheduled = datetime.combine(day, time(hour), SH)
                if scheduled > local:
                    return scheduled
        day += timedelta(days=1)


def refresh(args, dest):
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("screen_persistence.py")),
           "--study", str(args.study), "--capture-root", str(args.study), "--calendar", str(args.calendar),
           "--repo", str(args.repo), "--source-daily", str(args.source_daily),
           "--candidate-paper", str(args.candidate_paper)]
    raw = subprocess.check_output(cmd, timeout=3600)
    report = json.loads(raw)
    if report["protocol_sha256"] != PROTOCOL_SHA:
        raise ValueError("Report protocol differs")
    semantic = {k:v for k,v in report.items() if k != "observed_at"}
    pin = sha256(json.dumps(semantic, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    archive = dest / "reports" / (pin + ".json")
    if not archive.exists():
        publish(archive, report)
    receipt = {"state":"OBSERVED", "observed_at":report["observed_at"], "report":str(archive),
               "protocol_sha256":PROTOCOL_SHA, "summary":report["summary"]}
    publish(dest / "latest.json", receipt, replace=True)
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "calendar", "repo", "source-daily", "candidate-paper", "output"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--watch", action="store_true")
    args = cli.parse_args()
    dest = args.output.resolve()
    protocol = read_pin(args.study / "discovery-protocol.json", PROTOCOL_SHA)
    _, dates = schedule(protocol, args.calendar)
    protected = [path.resolve() for path in (args.study, args.source_daily, args.candidate_paper, args.repo)]
    if any(dest == p or p in dest.parents or dest in p.parents for p in protected):
        raise ValueError("Report directory overlaps an input")
    dest.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        while True:
            try:
                receipt = refresh(args, dest)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                if not args.watch:
                    raise
                publish(dest / "error.json", {"observed_at":datetime.now(timezone.utc).isoformat(),
                        "error":type(exc).__name__}, replace=True)
            else:
                scope = receipt["summary"]["coverage"]
                terminal_missing = "MISSING_SEAL" in scope and set(scope) <= {"MISSING_SEAL", "MATURE"}
                if not args.watch or terminal_missing or receipt["summary"]["decision"] in {"ADVANCE_TO_SEPARATE_NATIVE_STUDY", "REJECT"}:
                    return
            next_at = next_read(datetime.now(timezone.utc), dates[0][2])
            publish(dest / "next.json", {"next_read":next_at.isoformat(), "protocol_sha256":PROTOCOL_SHA}, replace=True)
            while (gap := (next_at - datetime.now(timezone.utc)).total_seconds()) > 0:
                sleep(min(60,gap))


if __name__ == "__main__":
    main()
