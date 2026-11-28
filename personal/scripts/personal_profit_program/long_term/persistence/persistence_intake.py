"""Read one scheduled M4 persistence observation. Print a seal proposal to stdout."""
import argparse
import json
import math
from pathlib import Path
import re

from qtrade.research.personal.contract import mainboard_code
from qtrade.research.personal_forward_signals import SCHEMA, calendar_sessions, session_time, timestamp
from qtrade.research.personal_p4_forward import MODEL_SHA256, POLICY_ID, TRAINING_ID
from qtrade.research.personal_source_observations import clock_now, digest, read_pinned, require, safe_path

PROTOCOL = "3498482390b6c4c5f5b68c96241311221c93e5e650503bf09490c527a6fa3bf9"


def schedule(protocol, sessions):
    at = sessions.index(protocol["first_signal_date"])
    require(sessions[at-1] == protocol["prior_date"], "PERSISTENCE_LAG_DATE")
    return [{"number":i+1, "signal_session":sessions[at+i], "prior_signal_session":sessions[at+i-1],
             "entry_session":sessions[at+i+protocol["entry_offset"]],
             "endpoint_session":sessions[at+i+protocol["endpoint_offset"]],
             "opens_at":session_time(sessions[at+i],15).isoformat(),
             "deadline_at":session_time(sessions[at+i+1],9,30).isoformat()} for i in range(protocol["signal_sessions"])]


def head(rows, day, ready, generated):
    require(isinstance(rows,list) and bool(rows), "PERSISTENCE_NO_SCORES")
    seen = set()
    eligible = []
    for row in rows:
        code = row["instrument"]
        require(isinstance(code,str) and code not in seen and row["session"]==day and
                row["state"] in {"ELIGIBLE","INELIGIBLE","UNKNOWN"}, "PERSISTENCE_SCORE_IDENTITY")
        seen.add(code)
        if "available_at" in row:
            require(session_time(day,15) <= timestamp(row["available_at"]) <= ready <= generated,
                    "PERSISTENCE_SCORE_CLOCK")
        if row["state"]!="ELIGIBLE":
            require(row["rank"] is None,"PERSISTENCE_INELIGIBLE_RANK")
            continue
        value = row["score"]
        if type(value) not in (int,float) or not math.isfinite(value):
            require(row["rank"] is None, "PERSISTENCE_NONFINITE_PUBLISHED_RANK")
            continue
        eligible.append((float(value),code,row["rank"]))
    eligible.sort(key=lambda item:(-item[0],item[1]))
    require(all(type(rank) is int and rank==i for i,(_,_,rank) in enumerate(eligible,1)),
            "PERSISTENCE_PUBLISHED_ORDER")
    board = [{"instrument":code,"score":value,"published_rank":rank}
             for value,code,rank in eligible if mainboard_code(code)]
    return board[:3],len(board)


def verify(doc, day, sessions, protocol, moment):
    i=sessions.index(day)
    next_day=sessions[i+1]
    key=doc["key"]
    model=doc["model"]
    source=doc["source"]
    require(doc.get("schema_version")==SCHEMA and doc["mode"]=="FORWARD_SIGNAL_ONLY" and doc["state"]=="READY"
            and digest({k:v for k,v in doc.items() if k!="content_hash"})==doc["content_hash"],
            "PERSISTENCE_ORIGINAL_SIGNAL")
    require(model["model_id"]==protocol["model_id"] and model["training_id"]==TRAINING_ID
            and model["files"]["model.txt"]==MODEL_SHA256 and model["result_sha256"]==protocol["model_result_sha256"]
            and key==dict(model_id=protocol["model_id"],data_pin=source["data_pin"],
                          decision_session=next_day,policy_id=POLICY_ID)
            and doc["signal_run_id"]==digest(key) and doc["effective_session"]==next_day
            and source["last_expected_close"]==day and source["state"]=="READY/FRESH"
            and doc["feature_input"]["source_data_pin"]==source["data_pin"]
            and doc["calendar_input"]["sha256"]==protocol["calendar_sha256"],
            "PERSISTENCE_MODEL_DATE_OR_SOURCE")
    require(all(doc[k] is False for k in ("rolling_enabled","live_trading_enabled","execution_admitted",
                                          "paper_admission","pickle_loaded"))
            and doc["model_fit_count"]==doc["processor_fit_count"]==0
            and all(doc.get(k) is None for k in ("evidence_kind","risk_observation","paired_baseline_source")),
            "PERSISTENCE_PURE_FROZEN_INFERENCE")
    require(doc["label"]==dict(id="hfq_next_open_5session_v1",entry_session=next_day,
            endpoint_session=sessions[i+6],state="WAITING_MATURITY",values=None), "PERSISTENCE_LABEL_DESCRIPTOR")
    ready,generated,seen,available=map(timestamp,(source["ready_at"],doc["generated_at"],
                                                  doc["first_seen_at"],doc["decision_available_at"]))
    require(session_time(day,15)<=ready<=generated<=seen<=available<=moment
            and available<session_time(next_day,9,30),"PERSISTENCE_PUBLICATION_CLOCK")
    if "market_filter_observation" in doc:
        market=doc["market_filter_observation"]
        require(market["signal_session"]==day and timestamp(market["available_at"])<=ready,
                "PERSISTENCE_MARKET_CLOCK")
    top,count=head(doc["predictions"],day,ready,generated)
    return {"signal_session":day,"effective_session":next_day,"eligible_mainboard_count":count,"top3":top,
            "model_id":model["model_id"],"training_id":model["training_id"],"model_result_sha256":model["result_sha256"],
            "model_sha256":MODEL_SHA256,"source_data_sha256":source["data_pin"],"signal_run_id":doc["signal_run_id"],
            "scores_sha256":digest(doc["predictions"]),"signal_content_sha256":doc["content_hash"],
            "source_ready_at":source["ready_at"],"generated_at":doc["generated_at"],"first_seen_at":doc["first_seen_at"],
            "decision_available_at":doc["decision_available_at"]}


def locate(root, day, sessions, protocol, moment):
    directory=safe_path(root/"signal-requests"/day)
    decisions=sorted(directory.glob("*-decision.json"))
    require(len(decisions)<=1,"PERSISTENCE_AMBIGUOUS_DECISIONS")
    originals={}
    decision=None
    if decisions:
        doc,file_pin=read_pinned(decisions[0])
        require(decisions[0].name==doc["content_hash"]+"-decision.json","PERSISTENCE_DECISION_NAME")
        projection=verify(doc,day,sessions,protocol,moment)
        original_path=root/"signals"/"signals"/(doc["signal_run_id"]+".json")
        # If the underlying publication is present, verify both archives agree.
        if original_path.is_file():
            original,original_pin=read_pinned(original_path)
            signal={k:v for k,v in doc.items() if k not in {"market_filter_observation","content_hash"}}
            require(original=={**signal,"content_hash":digest(signal)},"PERSISTENCE_ORIGINAL_DISAGREES")
            projection.update(original_signal_file_sha256=original_pin)
        decision={**projection,"path":str(decisions[0]),"file_sha256":file_pin,"source_type":"P4_DECISION"}
    # Resolve original P4 signal IDs via this day's requests only. Never traverse the historic signal archive.
    for path in sorted(directory.glob("*.json")):
        if not re.fullmatch(r"[0-9a-f]{64}\.json",path.name):
            continue
        req,_=read_pinned(path)
        require(path.stem==digest(req),"PERSISTENCE_REQUEST_NAME")
        if req.get("policy_id")!=POLICY_ID or req.get("source",{}).get("last_expected_close")!=day:
            continue
        key=dict(model_id=req["model"]["model_id"],data_pin=req["source"]["data_pin"],
                 policy_id=req["policy_id"],decision_session=req["decision_session"])
        original_path=root/"signals"/"signals"/(digest(key)+".json")
        if original_path.is_file():
            if decision and digest(key)==decision["signal_run_id"]:
                continue
            doc,file_pin=read_pinned(original_path)
            run=verify(doc,day,sessions,protocol,moment)
            require(digest(key)==doc["signal_run_id"]==original_path.stem and
                    doc["request_binding"]==digest({**req,"model":doc["model"]}) and
                    all(doc["model"].get(k)==v for k,v in req["model"].items()),"PERSISTENCE_ARCHIVE_BINDING")
            originals[doc["signal_run_id"]]={**run,"path":str(original_path),"file_sha256":file_pin,
                                             "source_type":"P4_ORIGINAL_SIGNAL"}
    if decision:
        require(not originals,"PERSISTENCE_CONFLICTING_ORIGINAL_SIGNAL")
        return decision
    require(len(originals)<=1,"PERSISTENCE_AMBIGUOUS_ORIGINALS")
    return next(iter(originals.values()),None)


def calculate(prior, current):
    previous={r["instrument"] for r in prior["top3"]}
    baseline=[x["instrument"] for x in current["top3"]]
    keep=[code for code in baseline if code in previous]
    return {"baseline_top3":baseline,"retained":keep,"removed":[code for code in baseline if code not in previous],
            "treatment_cash_slots":3-len(keep),"baseline_cash_slots":3-len(baseline),"denominator_slots":3}


def run(mode, calendar, root=None, day=None, *, clock=clock_now):
    protocol,_=read_pinned(Path(__file__).with_name("discovery-protocol.json"),PROTOCOL)
    cal,_=read_pinned(calendar,protocol["calendar_sha256"])
    sessions=calendar_sessions(cal)
    planned=schedule(protocol,sessions)
    moment=clock()
    base={"protocol_sha256":PROTOCOL,"calendar_sha256":protocol["calendar_sha256"],"mode":mode,
          "scheduled_count":len(planned),"read_at":moment.isoformat(),"first_signal_session":planned[0]["signal_session"],
          "last_signal_session":planned[-1]["signal_session"],"last_endpoint_session":planned[-1]["endpoint_session"]}
    if mode=="preview":
        return {**base,"state":"SCHEDULE_ONLY","registered_by_this_command":0,"schedule":planned}
    root=safe_path(root)
    if mode=="lag":
        lag=locate(root,protocol["prior_date"],sessions,protocol,moment)
        return {**base,"state":"LAG_VERIFIED" if lag else "WAITING_LAG_SIGNAL","prior":lag,
                "counts_as_new_signal":False}
    slot=next((s for s in planned if s["signal_session"]==day),None)
    require(slot is not None,"PERSISTENCE_OUTSIDE_FROZEN_SAMPLE")
    if moment<timestamp(slot["opens_at"]):
        return {**base,**slot,"state":"WAITING_SIGNAL_CLOSE"}
    if moment>=timestamp(slot["deadline_at"]):
        return {**base,**slot,"state":"MISSED_WINDOW"}
    prior=locate(root,slot["prior_signal_session"],sessions,protocol,moment)
    current=locate(root,day,sessions,protocol,moment)
    end=clock()
    require(moment<=end,"PERSISTENCE_NONMONOTONIC_CLOCK")
    result={**base,**slot,"read_completed_at":end.isoformat(),"prior":prior,"current":current}
    if end>=timestamp(slot["deadline_at"]):
        return {**result,"state":"MISSED_WINDOW"}
    if prior is None or current is None:
        return {**result,"state":"WAITING_ORIGINAL_SIGNAL"}
    metrics=calculate(prior,current)
    full=len(prior["top3"])==len(current["top3"])==3
    return {**result,**metrics,"state":"READY_TO_SEAL" if full else "INSUFFICIENT_TOP3"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="mode",required=True)
    for name in ("preview","lag","observe"):
        cmd=subs.add_parser(name)
        cmd.add_argument("--calendar",type=Path,required=True)
        if name!="preview":
            cmd.add_argument("--p4-daily",type=Path,required=True)
        if name=="observe":
            cmd.add_argument("--session",required=True)
    a=parser.parse_args()
    try:
        print(json.dumps(run(a.mode,a.calendar,getattr(a,"p4_daily",None),getattr(a,"session",None)),
                         ensure_ascii=False,sort_keys=True,allow_nan=False))
    except (ValueError,KeyError,IndexError,TypeError,OSError) as error:
        print(json.dumps({"state":"REJECTED_INPUT","reason":str(error)},ensure_ascii=False))
        raise SystemExit(2)
