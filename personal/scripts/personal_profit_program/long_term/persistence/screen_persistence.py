"""Read sealed M4 heads and subsequent P3 H5 observations. Output JSON to stdout."""
import argparse
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from functools import cached_property
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys


PROTOCOL_SHA = "3498482390b6c4c5f5b68c96241311221c93e5e650503bf09490c527a6fa3bf9"
SH = timezone(timedelta(hours=8))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_hash(value):
    return sha256(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def read_pin(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "FILE_HASH_MISMATCH:" + path.name)
    return json.loads(raw)


def schedule(protocol, calendar_file):
    definition = read_pin(calendar_file, protocol["calendar_sha256"])
    require(definition["timezone"] == "Asia/Shanghai", "CALENDAR_TIMEZONE")
    first = date.fromisoformat(definition["valid_from"])
    last = date.fromisoformat(definition["valid_through"])
    closed = set(definition["weekday_closures"])
    dates = [first + timedelta(days=index) for index in range((last - first).days + 1)]
    calendar = [day.isoformat() for day in dates if day.weekday() < 5 and day.isoformat() not in closed]
    start = calendar.index(protocol["first_signal_date"])
    require(calendar[start - 1] == protocol["prior_date"] and start + 19 + 6 < len(calendar), "CALENDAR_HORIZON")
    return calendar, [(calendar[i], calendar[i + 1], calendar[i + 6]) for i in range(start, start + 20)]


def local(day, hour, minute=0):
    return datetime.combine(date.fromisoformat(day), time(hour, minute), SH)


def seal_inputs(path, day, entry, now, verify_record=None):
    if not path.is_file():
        return None, ("MISSING_SEAL" if now >= local(entry, 9, 30) else "WAITING_SEAL")
    seal = json.loads(path.read_bytes())
    claimed = seal.pop("seal_sha256")
    require(canonical_hash(seal) == claimed, "SEAL_HASH_MISMATCH")
    require(seal["schema"] == "qtrade.persistence-preopen-seal.v1" and seal["state"] == "SEALED"
            and seal["signal_date"] == day and seal["protocol_sha256"] == PROTOCOL_SHA, "SEAL_BINDING")
    observed = datetime.fromisoformat(seal["sealed_at"])
    require(observed.utcoffset() is not None and local(day, 15) <= observed < local(entry, 9, 30)
            and observed <= now, "SEAL_CLOCK")
    require(isinstance(seal["current_head"], list) and isinstance(seal["kept"], list), "SEAL_HEAD_TYPES")
    names = [row["instrument"] for row in seal["current_head"]]
    kept = seal["kept"]
    require(len(names) <= 3 and len(set(names)) == len(names)
            and all(re.fullmatch(r"(?:SH60[0135]|SZ00[0123])\d{3}", name) for name in names)
            and len(set(kept)) == len(kept) and set(kept) <= set(names), "SEAL_MEMBERS")
    if verify_record is not None:
        verify_record({**seal, "seal_sha256": claimed})
    return {"current_head": names, "kept": kept, "seal_sha256": claimed}, "VALID"


class ForwardSources:
    def __init__(self, daily, paper, calendar, now):
        self.daily, self.paper, self.calendar, self.now = daily, paper, calendar, now

    @cached_property
    def candidate(self):
        from qtrade.research.personal_p4_observation import account_read_only
        snapshot = account_read_only(self.paper)
        require(snapshot["config"]["account_id"] == "personal-p4-m4-s1-ma60", "ETF_ANCHOR_ACCOUNT")
        return snapshot

    def stock_returns(self, names, entry, endpoint):
        from label_endpoint_market import Market, PinnedInputs
        from label_endpoint_values import h5_value
        from qtrade.research.personal_p4_daily import shared_bundle
        state = json.loads((self.daily / "state.json").read_bytes())
        if state["last_session"] < endpoint:
            return {"state": "WAITING_MARKET_PUBLICATION", "source_through": state["last_session"]}
        bundle = shared_bundle(self.daily, endpoint)
        source = Path(bundle["root"]).resolve()
        require(source.is_relative_to((self.daily / "snapshots" / endpoint).resolve()), "MARKET_ROOT_SCOPE")
        inputs = PinnedInputs()
        reference = {"path": str(source / "manifest.json"), "sha256": bundle["manifest_pin"]}
        market = Market(reference, self.daily / "collection", self.calendar, self.now, inputs)
        require(market.through == endpoint, "MARKET_ENDPOINT")
        values = {code: h5_value(market, code, entry, endpoint) for code in names}
        inputs.verify()
        return {"state": "OBSERVED", "values": values, "market_manifest": reference,
                "source_observed_at": market.observed_at, "input_sha256": inputs.files}

    def etf_return(self, entry, endpoint):
        from qtrade.research.personal_p4_stage_report import _benchmark_open
        snap = self.candidate
        calendar = snap["config"]["calendar"]
        proof, pins = {}, {}
        for day in (entry, endpoint):
            if day not in snap["state"]["completed_sessions"] or day not in calendar:
                return {"state": "WAITING_ETF_ACCOUNT_ANCHOR", "session": day}
            index = calendar.index(day)
            if index + 1 >= len(calendar) or self.calendar[self.calendar.index(day) + 1] != calendar[index + 1]:
                return {"state": "ETF_NEXT_SESSION_UNVERIFIED", "session": day}
            matches = [row for row in snap["intents"] if row["signal_session"] == day]
            intent = matches[0] if len(matches) == 1 else None
            proof[day] = _benchmark_open(self.daily, day, calendar[index + 1], intent, pins)
        if any(item["state"] != "VERIFIED" for item in proof.values()):
            return {"state": "ETF_ENDPOINT_UNAVAILABLE", "endpoints": proof}
        for name, pin in pins.items():
            require(sha256(Path(name).read_bytes()).hexdigest() == pin, "ETF_INPUT_CHANGED")
        ret = proof[endpoint]["hfq_open"] / proof[entry]["hfq_open"] - 1
        require(math.isfinite(ret), "ETF_RETURN_NONFINITE")
        return {"state": "MATURE", "gross": ret, "endpoints": proof}


def session_row(days, seals, now, sources, verify_record=None):
    day, entry, endpoint = days
    row = {"signal_date": day, "entry": entry, "endpoint": endpoint}
    try:
        selected, state = seal_inputs(seals / (day + ".json"), day, entry, now, verify_record)
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {**row, "state": "INVALID_SEAL", "reason": str(error)}
    if selected is None:
        return {**row, "state": state}
    row.update(selected)
    names, kept = selected["current_head"], selected["kept"]
    if len(names) < 3:
        return {**row, "state": "INSUFFICIENT_HEAD"}
    if now < local(endpoint, 15):
        return {**row, "state": "NOT_MATURE"}
    try:
        markets = sources.stock_returns(names, entry, endpoint)
    except FileNotFoundError as error:
        return {**row, "state": "MISSING_STOCK_SOURCE", "reason": str(error)}
    except (ValueError, OSError, KeyError, IndexError, TypeError) as error:
        return {**row, "state": "STOCK_SOURCE_UNVERIFIED", "reason": str(error)}
    row["stock_evidence"] = markets
    if markets["state"] != "OBSERVED":
        return {**row, "state": markets["state"]}
    values = markets["values"]
    if any(code not in values or values[code]["state"] != "OBSERVED_H5"
           or not math.isfinite(values[code]["value"]) for code in names):
        return {**row, "state": "INCOMPLETE_STOCK_ENDPOINTS"}
    baseline = math.fsum(values[code]["value"] for code in names) / 3
    treatment = math.fsum(values[code]["value"] for code in kept) / 3
    # Adding the omitted contributions directly avoids cancellation across shared slots.
    improvement = -math.fsum(values[code]["value"] for code in names if code not in kept) / 3
    try:
        etf = sources.etf_return(entry, endpoint)
    except (ValueError, OSError, KeyError, IndexError, TypeError) as error:
        etf = {"state": "ETF_SOURCE_UNVERIFIED", "reason": str(error)}
    row.update(state="MATURE", baseline_gross=baseline, treatment_gross=treatment,
               relative_gross=improvement, removed_slots=3 - len(kept), cash_gross=0.0, etf=etf)
    if etf["state"] == "MATURE":
        row.update(baseline_minus_same_exposure_etf=baseline - etf["gross"],
                   treatment_minus_same_exposure_etf=treatment - etf["gross"] * len(kept) / 3)
    return row


def aggregate(rows):
    require(len(rows) == 20 and [r["signal_date"] for r in rows] == sorted({r["signal_date"] for r in rows}),
            "TWENTY_FIXED_SESSIONS")
    counts = dict(Counter(row["state"] for row in rows))
    result = {"coverage": counts, "mature_sessions": counts.get("MATURE", 0), "scheduled_sessions": 20,
              "full_sample": None, "halves": None, "cash_benchmark_gross": 0.0}
    if result["mature_sessions"] < 20:
        return {**result, "decision": "INSUFFICIENT_EVIDENCE"}
    def section(group):
        return {"sessions": len(group), "from": group[0]["signal_date"], "through": group[-1]["signal_date"],
                "baseline_mean": math.fsum(r["baseline_gross"] for r in group) / len(group),
                "treatment_mean": math.fsum(r["treatment_gross"] for r in group) / len(group),
                "relative_mean": math.fsum(r["relative_gross"] for r in group) / len(group),
                "removed_slots": sum(r["removed_slots"] for r in group)}
    full, halves = section(rows), [section(rows[:10]), section(rows[10:])]
    best = max(rows, key=lambda r: r["relative_gross"])
    remaining = math.fsum(r["relative_gross"] for r in rows if r["signal_date"] != best["signal_date"])
    positive = math.fsum(max(0, r["relative_gross"]) for r in rows)
    paired = [r for r in rows if r["etf"]["state"] == "MATURE"]
    aux = {"matched_sessions": len(paired), "baseline_minus_etf_mean": None, "treatment_minus_same_exposure_etf_mean": None}
    if paired:
        aux.update(baseline_minus_etf_mean=math.fsum(r["baseline_minus_same_exposure_etf"] for r in paired) / len(paired),
                   treatment_minus_same_exposure_etf_mean=math.fsum(r["treatment_minus_same_exposure_etf"] for r in paired) / len(paired))
    checks = {"positive_treatment_mean": full["treatment_mean"] > 0,
              "removed_in_each_half": all(h["removed_slots"] > 0 for h in halves),
              "positive_relative_each_half": all(h["relative_mean"] > 0 for h in halves),
              "positive_without_best_signal": remaining > 0}
    return {**result, "full_sample": full, "halves": halves, "screen_conditions": checks,
            "etf_attribution": aux, "best_contribution_date": best["signal_date"],
            "best_relative": best["relative_gross"], "best_share_of_positive_relative": max(0, best["relative_gross"]) / positive if positive else None,
            "relative_sum_without_best": remaining,
            "decision": "ADVANCE_TO_SEPARATE_NATIVE_STUDY" if all(checks.values()) else "REJECT"}


def read_window(days, capture, now, sources):
    from capture_persistence import check_lag, check_seal, stamp
    lag_path = capture / "enrollment.json"
    previous_day = "2026-11-20"
    lag = previous_head = None
    rows = []
    for number, (day, entry, endpoint) in enumerate(days, 1):
        slot = {"number": number, "signal_session": day, "prior_signal_session": previous_day,
                "entry_session": entry, "endpoint_session": endpoint,
                "opens_at": local(day,15).isoformat(), "deadline_at":local(entry,9,30).isoformat()}
        if number == 1 and lag_path.is_file():
            enrollment = json.loads(lag_path.read_bytes())
            lag = previous_head = check_lag(enrollment, slot)
            require(stamp(enrollment["sealed_at"]) <= now, "FUTURE_INITIAL_LAG")
        next_head = None
        def verify(record):
            nonlocal next_head
            require(lag is not None, "SEAL_WITHOUT_ENROLLMENT")
            require(not (capture / "missing" / (day + ".json")).exists(), "CONFLICTING_MISSING_AND_SEAL")
            next_head = check_seal(record, slot, previous_head)
        row = session_row((day,entry,endpoint), capture / "seals", now, sources, verify)
        rows.append(row)
        previous_day, previous_head = day, next_head
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, help="Directory with enrollment.json and seals/. Defaults to study directory.")
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True, help="Pinned deployed source checkout containing long_term/forward")
    parser.add_argument("--source-daily", type=Path, required=True)
    parser.add_argument("--candidate-paper", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    term = repo / "scripts/personal_profit_program/long_term"
    sys.path[:0] = [str(repo / "src"), str(term), str(term / "forward")]
    protocol = read_pin(args.study / "discovery-protocol.json", PROTOCOL_SHA)
    calendar, days = schedule(protocol, args.calendar)
    now = datetime.now(timezone.utc)
    sources = ForwardSources(args.source_daily.resolve(), args.candidate_paper.resolve(), calendar, now)
    rows = read_window(days, args.capture_root or args.study, now, sources)
    report = {"schema": "qtrade.persistence-h5-screen.v1", "observed_at": now.isoformat(), "protocol_sha256": PROTOCOL_SHA,
              "summary": aggregate(rows), "sessions": rows}
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
