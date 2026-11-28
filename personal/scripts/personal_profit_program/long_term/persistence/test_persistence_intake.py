import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import persistence_intake as p

HERE = Path(__file__).resolve().parent
CAL = HERE/"approved-calendar.json"
PROTOCOL,_ = p.read_pinned(HERE/"discovery-protocol.json",p.PROTOCOL)
SESSIONS = p.calendar_sessions(p.read_pinned(CAL,PROTOCOL["calendar_sha256"])[0])
LAG, FIRST = PROTOCOL["prior_date"],PROTOCOL["first_signal_date"]
MOMENT = p.timestamp("2026-11-23T17:00:00+08:00")


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False),encoding="utf-8")


def publication(day, names, *, source_digit="1"):
    i=SESSIONS.index(day)
    sess=SESSIONS[i+1]
    moment=day+"T16:00:00+08:00"
    src={"data_pin":source_digit*64,"ready_at":moment,"last_expected_close":day,"state":"READY/FRESH"}
    model={"model_id":PROTOCOL["model_id"],"training_id":p.TRAINING_ID,
           "files":{"model.txt":p.MODEL_SHA256},"result_sha256":PROTOCOL["model_result_sha256"]}
    k={"model_id":model["model_id"],"data_pin":src["data_pin"],"policy_id":p.POLICY_ID,"decision_session":sess}
    req={"model":model,"source":src,"decision_session":sess,"policy_id":p.POLICY_ID}
    rows=[{"instrument":n,"score":5.0-i,"session":day,"rank":i+1,"state":"ELIGIBLE","available_at":moment}
          for i,n in enumerate(names)]
    d=dict(schema_version=p.SCHEMA,mode="FORWARD_SIGNAL_ONLY",state="READY",source=src,key=k,model=model,
           effective_session=sess,calendar_input={"sha256":PROTOCOL["calendar_sha256"]},feature_input={"source_data_pin":src["data_pin"]},
           signal_run_id=p.digest(k),generated_at=moment,first_seen_at=moment,decision_available_at=moment,
           predictions=rows,request_binding=p.digest(req),label={"id":"hfq_next_open_5session_v1","entry_session":sess,
           "endpoint_session":SESSIONS[i+6],"state":"WAITING_MATURITY","values":None},processor_fit_count=0,model_fit_count=0)
    d.update(dict.fromkeys(["rolling_enabled","live_trading_enabled","execution_admitted","paper_admission","pickle_loaded"],False))
    return req,d


def store(root,day,body,*,decision=True,original=False,req=None):
    day_root=root/"signal-requests"/day
    if req:
        save(day_root/(p.digest(req)+".json"),req)
    if original:
        save(root/"signals"/"signals"/(body["signal_run_id"]+".json"),{**body,"content_hash":p.digest(body)})
    d=copy.deepcopy(body)
    if decision:
        d["market_filter_observation"]={"signal_session":day,"available_at":d["generated_at"]}
        identity=p.digest(d)
        save(day_root/(identity+"-decision.json"),{**d,"content_hash":identity})


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.original=("SH600001","SH600002","SH600003")
        self.today=("SH600003","SZ000002","SH600001")

    def pair(self, today=None):
        for day,names in [(LAG,self.original),(FIRST,self.today if today is None else today)]:
            req,signal=publication(day,names)
            store(self.root,day,signal,req=req,original=True)

    def test_calendar_has_20_fixed_signals_and_6_day_positive_horizon(self):
        v=p.run("preview",CAL,clock=lambda:MOMENT)
        self.assertEqual((len(v["schedule"]),v["last_signal_session"],v["last_endpoint_session"]),
                         (20,"2026-12-18","2026-12-28"))
        self.assertEqual((v["schedule"][0]["prior_signal_session"],v["schedule"][0]["entry_session"],
                          v["schedule"][0]["endpoint_session"]),("2026-11-20","2026-11-24","2026-12-01"))

    def test_two_frozen_decisions_cash_slot_and_provenance(self):
        self.pair()
        v=p.run("observe",CAL,self.root,FIRST,clock=lambda:MOMENT)
        self.assertEqual((v["state"],v["baseline_top3"],v["retained"],v["treatment_cash_slots"]),
                         ("READY_TO_SEAL",list(self.today),["SH600003","SH600001"],1))
        self.assertIn("original_signal_file_sha256",v["current"])
        self.assertEqual(p.run("lag",CAL,self.root,clock=lambda:MOMENT)["counts_as_new_signal"],False)

    def test_no_read_before_close_or_after_open(self):
        for t,state in [("2026-11-23T14:59:59+08:00","WAITING_SIGNAL_CLOSE"),
                        ("2026-11-24T09:30:00+08:00","MISSED_WINDOW")]:
            with patch.object(p,"locate",side_effect=AssertionError):
                self.assertEqual(p.run("observe",CAL,self.root,FIRST,clock=lambda:p.timestamp(t))["state"],state)
        with self.assertRaises(ValueError):
            p.run("observe",CAL,self.root,LAG,clock=lambda:MOMENT)

    def test_partial_head_missing_is_never_substituted(self):
        self.pair(today=["SH600001","SH688003"])
        v=p.run("observe",CAL,self.root,FIRST,clock=lambda:MOMENT)
        self.assertEqual((v["state"],v["baseline_cash_slots"],v["current"]["eligible_mainboard_count"]),
                         ("INSUFFICIENT_TOP3",2,1))

    def test_actual_fallback_and_conflicting_signal(self):
        req,s=publication(FIRST,self.today)
        store(self.root,FIRST,s,req=req,decision=False,original=True)
        c=p.locate(self.root,FIRST,SESSIONS,PROTOCOL,MOMENT)
        self.assertEqual(c["source_type"],"P4_ORIGINAL_SIGNAL")
        req2,s2=publication(FIRST,self.today,source_digit="2")
        store(self.root,FIRST,s2,req=req2,original=True)
        with self.assertRaisesRegex(ValueError,"CONFLICTING"):
            p.locate(self.root,FIRST,SESSIONS,PROTOCOL,MOMENT)

    def test_changed_ranks_dates_model_or_late_observation_rejected(self):
        _,s=publication(FIRST,self.today)
        for path,val in [(("predictions",0,"rank"),2),(("predictions",0,"session"),LAG),
                          (("model","result_sha256"),"0"*64),(("first_seen_at",),"2026-11-24T09:30:00+08:00"),
                          (("predictions",0,"available_at"),"2026-11-24T12:00:00+08:00")]:
            d=copy.deepcopy(s)
            x=d
            for k in path[:-1]:
                x=x[k]
            x[path[-1]]=val
            d["content_hash"]=p.digest(d)
            with self.assertRaises(ValueError):
                p.verify(d,FIRST,SESSIONS,PROTOCOL,MOMENT)

    def test_read_that_finishes_at_deadline_cannot_seal(self):
        self.pair()
        times=iter([MOMENT,p.timestamp("2026-11-24T09:30:00+08:00")])
        self.assertEqual(p.run("observe",CAL,self.root,FIRST,clock=lambda:next(times))["state"],"MISSED_WINDOW")

    def test_ties_interest_board_and_risk_order(self):
        _,s=publication(FIRST,["SH688001","SH600001","SH600002","SZ000001"])
        rows=s["predictions"]
        rows[2]["score"]=rows[1]["score"]
        rows[3]["state"],rows[3]["rank"]="UNKNOWN",None
        top,count=p.head(list(reversed(rows)),FIRST,MOMENT,MOMENT)
        self.assertEqual(([x["instrument"] for x in top],count),(["SH600001","SH600002"],2))


if __name__=="__main__":
    unittest.main()
