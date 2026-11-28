"""Collect the frozen 20-session prospective diagnostic from the read-only P4 intake."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PROTOCOL = "3498482390b6c4c5f5b68c96241311221c93e5e650503bf09490c527a6fa3bf9"
PRIOR_DATE = "2026-11-20"
UTC = timezone.utc
SHANGHAI = timezone(timedelta(hours=8))
SEAL_SCHEMA = "qtrade.persistence-preopen-seal.v1"
LAG_SCHEMA = "qtrade.persistence-initial-lag.v1"
MISSING_SCHEMA = "qtrade.persistence-missed-window.v1"


def require(ok, code):
    if not ok:
        raise ValueError(code)


def now():
    return datetime.now(UTC)


def stamp(value):
    t = datetime.fromisoformat(value)
    require(t.utcoffset() is not None, "timezone_required")
    return t.astimezone(UTC)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def signed(data, key):
    return {**data, key: sha256(canonical(data)).hexdigest()}


def verify_signed(record, key, schema):
    require(record["schema"] == schema and record["protocol_sha256"] == PROTOCOL, "wrong_frozen_record")
    require(signed({k: v for k, v in record.items() if k != key}, key) == record, "record_digest")


def read(path):
    require(path.is_file() and not path.is_symlink(), "unsafe_record")
    return json.loads(path.read_bytes())


def sync_dir(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(path, obj, *, replace=False, before_commit=None):
    """Write a complete file, with no replacement of immutable receipts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    require(path.parent == path.parent.resolve(), "unsafe_output_parent")
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(obj) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        if before_commit is not None and not before_commit():
            return False
        if replace:
            os.replace(name, path)
        else:
            os.link(name, path)
        sync_dir(path.parent)
        return True
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def single_writer(root):
    path = root / "capture.lock"
    require(not path.is_symlink(), "unsafe_lock")
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def invoke(calendar, daily, mode, day=None):
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("persistence_intake.py")),
           mode, "--calendar", str(calendar)]
    if mode != "preview":
        cmd += ["--p4-daily", str(daily)]
    if mode == "observe":
        cmd += ["--session", day]
    process = subprocess.run(cmd, capture_output=True, timeout=90, check=False)
    require(process.returncode == 0, "intake_" + mode + "_rejected")
    return json.loads(process.stdout)


def schedule(response):
    rows = response["schedule"]
    require(response["protocol_sha256"] == PROTOCOL and response["state"] == "SCHEDULE_ONLY"
            and response["mode"] == "preview" and len(rows) == response["scheduled_count"] == 20, "preview")
    previous = PRIOR_DATE
    for i, slot in enumerate(rows):
        start, end = [stamp(slot[k]).astimezone(SHANGHAI) for k in ("opens_at", "deadline_at")]
        require(slot["number"] == i + 1 and slot["prior_signal_session"] == previous
                and start.date().isoformat() == slot["signal_session"] and str(start.time()) == "15:00:00"
                and end.date().isoformat() == slot["entry_session"] and str(end.time()) == "09:30:00"
                and previous < slot["signal_session"] < slot["entry_session"] < slot["endpoint_session"], "schedule_window")
        if i:
            require(rows[i-1]["entry_session"] == slot["signal_session"], "schedule_continuity")
        previous = slot["signal_session"]
    require(rows[0]["signal_session"] == "2026-11-23", "first_session")
    return rows


def source_match(then, current):
    if then["file_sha256"] == current["file_sha256"]:
        return True
    # An original signal may gain a decision wrapper. The intake verifies the original byte hash.
    return (then["source_type"] == "P4_ORIGINAL_SIGNAL" and current["source_type"] == "P4_DECISION"
            and current.get("original_signal_file_sha256") == then["file_sha256"]
            and all(current[k] == then[k] for k in ("signal_session", "signal_run_id", "scores_sha256", "top3")))


def check_lag(item, first):
    verify_signed(item, "lag_sha256", LAG_SCHEMA)
    r = item["source_record"]
    require(item["state"] == "ENROLLED" and item["signal_date"] == PRIOR_DATE
            and r["state"] == "LAG_VERIFIED" and r["mode"] == "lag" and r["protocol_sha256"] == PROTOCOL
            and r["prior"]["signal_session"] == PRIOR_DATE and len(r["prior"]["top3"]) == 3
            and r["counts_as_new_signal"] is False
            and stamp(r["read_at"]) <= stamp(item["sealed_at"]) < stamp(first["deadline_at"]), "initial_lag")
    return r["prior"]


def check_seal(item, slot, prior):
    verify_signed(item, "seal_sha256", SEAL_SCHEMA)
    r = item["source_record"]
    require(item["state"] == "SEALED" and item["signal_date"] == slot["signal_session"]
            and r["state"] == "READY_TO_SEAL" and r["mode"] == "observe" and r["protocol_sha256"] == PROTOCOL
            and all(r[k] == slot[k] for k in slot)
            and r["current"]["signal_session"] == slot["signal_session"]
            and r["prior"]["signal_session"] == slot["prior_signal_session"], "signal_binding")
    require(stamp(slot["opens_at"]) <= stamp(r["read_at"]) <= stamp(r["read_completed_at"])
            <= stamp(item["sealed_at"]) < stamp(slot["deadline_at"]), "seal_clock")
    head = r["current"]["top3"]
    old = {row["instrument"] for row in r["prior"]["top3"]}
    codes = [row["instrument"] for row in head]
    keep = [code for code in codes if code in old]
    require(len(set(codes)) == len(codes) == len(old) == 3 and r["baseline_top3"] == codes
            and item["current_head"] == head and item["kept"] == r["retained"] == keep, "signal_projection")
    if prior is not None:
        require(source_match(prior, r["prior"]), "frozen_previous_head_changed")
    return r["current"]


def read_existing(path):
    return read(path) if os.path.lexists(path) else None


def cycle(root, slots, cli, clock=now):
    first = slots[0]
    deadline = stamp(first["deadline_at"])
    lag_path = root / "enrollment.json"
    lag = read_existing(lag_path)
    wait = "WAITING_INITIAL_LAG"
    if lag is None and clock() < deadline:
        result = cli("lag", None)
        taken = clock()
        if result["state"] == "LAG_VERIFIED" and taken < deadline:
            candidate = signed(dict(schema=LAG_SCHEMA, state="ENROLLED", protocol_sha256=PROTOCOL,
                                    signal_date=PRIOR_DATE, sealed_at=taken.isoformat(),
                                    source_record=result), "lag_sha256")
            check_lag(candidate, first)
            if publish(lag_path, candidate, before_commit=lambda: taken <= clock() < deadline):
                lag = candidate
    prior = check_lag(lag, first) if lag is not None else None
    sealed, missed = [], []
    for slot in slots:
        day = slot["signal_session"]
        path = root / "seals" / (day + ".json")
        missing = root / "missing" / (day + ".json")
        record = read_existing(path)
        absence = read_existing(missing)
        require(record is None or absence is None, "conflicting_disposition")
        start, end = stamp(slot["opens_at"]), stamp(slot["deadline_at"])
        if record is not None:
            require(lag is not None, "seal_without_initial_lag")
            prior = check_seal(record, slot, prior)
            sealed.append(day)
            continue
        if absence is not None:
            verify_signed(absence, "missing_sha256", MISSING_SCHEMA)
            require(absence["state"] == "MISSED_WINDOW" and absence["signal_date"] == day
                    and absence["deadline_at"] == slot["deadline_at"]
                    and stamp(absence["recorded_at"]) >= end, "missing_record_binding")
            missed.append(day)
            prior = None
            continue
        seen = clock()
        if seen < start:
            wait = "WAITING_SIGNAL_CLOSE" if lag is not None else wait
            break
        if seen < end and lag is not None:
            result = cli("observe", day)
            wait = result["state"]
            taken = clock()
            if wait == "READY_TO_SEAL" and start <= taken < end:
                candidate = signed(dict(schema=SEAL_SCHEMA, sealed_at=taken.isoformat(), signal_date=day,
                                        protocol_sha256=PROTOCOL, state="SEALED",
                                        current_head=result["current"]["top3"], kept=result["retained"],
                                        source_record=result), "seal_sha256")
                head = check_seal(candidate, slot, prior)
                if publish(path, candidate, before_commit=lambda: taken <= clock() < end):
                    prior = head
                    sealed.append(day)
                    continue
        seen = clock()
        if seen < end:
            break
        entry = signed(dict(schema=MISSING_SCHEMA, state="MISSED_WINDOW", protocol_sha256=PROTOCOL,
                            signal_date=day, deadline_at=slot["deadline_at"], recorded_at=seen.isoformat()),
                       "missing_sha256")
        publish(missing, entry)
        prior = None
        missed.append(day)
    done = len(sealed) + len(missed) == len(slots)
    health = dict(schema="qtrade.persistence-capture-health.v1", protocol_sha256=PROTOCOL,
                  observed_at=clock().isoformat(), state="SAMPLE_CLOSED" if done else wait,
                  enrolled=lag is not None, schedule_count=len(slots), sealed_dates=sealed, missing_dates=missed)
    publish(root / "health.json", health, replace=True)
    return health


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for arg in ("once", "watch"):
        mode.add_argument("--" + arg, action="store_true")
    for arg in ("calendar", "p4-daily", "root"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    root = args.root.absolute()
    daily = args.p4_daily.resolve(strict=True)
    calendar = args.calendar.resolve(strict=True)
    require(root == root.resolve() and root != daily and daily not in root.parents
            and root not in daily.parents and root not in calendar.parents, "output_overlap")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    def cli(mode, day):
        return invoke(calendar, daily, mode, day)
    with single_writer(root):
        while True:
            try:
                slots = schedule(cli("preview", None))
                health = cycle(root, slots, cli)
            except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
                reason = str(exc) if type(exc) is ValueError and str(exc).replace("_", "").isalnum() else type(exc).__name__
                health = dict(state="CAPTURE_ERROR", observed_at=now().isoformat(), reason=reason,
                              protocol_sha256=PROTOCOL)
                publish(root / "health.json", health, replace=True)
            if args.once or health["state"] == "SAMPLE_CLOSED":
                print(json.dumps(health, ensure_ascii=False, sort_keys=True))
                return 1 if health["state"] == "CAPTURE_ERROR" else 0
            time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
