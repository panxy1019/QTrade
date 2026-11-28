"""Synthetic isolated fixtures only: never vendor data, production QA or publication."""
from __future__ import annotations

import hashlib
import json
import os
import socket
from datetime import date, timedelta

import pyarrow.parquet as pq
import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research import retired_daily_extension_20261109 as retired
from qtrade.research import unified_daily_data as daily
from qtrade.research.research_dataset_acceptance import audit_dataset
from scripts import audit_unified_daily_data as native_audit
from scripts.collect_dynamic_pool import capture_partitioned
from test_unified_daily_data import BASE_DAYS as ORIGINAL_BASE_DAYS
from test_unified_daily_data import NEW_DAYS as ORIGINAL_NEW_DAYS
from test_unified_daily_data import ETF, STOCK, master, reference, vendor

ACTIVE = "sz.000001"
OUT = "2025-12-31"
HISTORY = [(date(2025, 9, 1)+timedelta(days=i)).isoformat() for i in range(110)
           if (date(2025, 9, 1)+timedelta(days=i)).weekday()<5][:64]
BASE_DAYS = [*HISTORY, *ORIGINAL_BASE_DAYS]
NEW_DAYS = [*HISTORY, *ORIGINAL_NEW_DAYS]


def calendar(end, sessions):
    start = BASE_DAYS[0]
    dates = [(date.fromisoformat(start)+timedelta(days=i)).isoformat()
             for i in range((date.fromisoformat(end)-date.fromisoformat(start)).days+1)]
    return reference([{'calendar_date':day,'is_trading_day':str(int(day in sessions))} for day in dates],
                     {'start_date':start,'end_date':end})


def tamper(path, value):
    """Intentional corruption of a private synthetic fixture, not a production writer."""
    path.write_bytes(json.dumps(value,sort_keys=True).encode())


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")

    def deny(*args, **kwargs):
        raise AssertionError("SYNTHETIC_FIXTURE_NETWORK_FORBIDDEN")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def scoped_master(folder):
    document = master([STOCK, ACTIVE, ETF])
    next(row for row in document["rows"] if row["code"] == STOCK)["outDate"] = OUT
    document["assembly"] = "ALL_EXPLICIT_UNIFIED_MEMBERS_COMPLETE_INDIVIDUAL_RESPONSES"
    document["fragments"] = []
    for row in document["rows"]:
        record = master([row["code"]]); record["rows"] = [row]
        record.update(request={"code": row["code"]}, sdk_terminal_page_rows=1, sdk_page_size=1000)
        name = f"metadata/stock-basic/{row['code']}.json"
        pool.write_json(folder / name, record)
        document["fragments"].append({"code": row["code"], "path": name, **daily.pin(folder/name)})
    return document


@pytest.fixture
def case(tmp_path):
    service = tmp_path / "SYNTHETIC_DATA_ONLY"
    base = service / "versions" / BASE_DAYS[-1]
    root = service / "versions" / NEW_DAYS[-1]
    metadata = scoped_master(base)
    pool.write_json(base / "master.json", metadata)
    pool.write_json(base / "calendar.json", calendar(BASE_DAYS[-1], BASE_DAYS))
    members = sorted([STOCK, ACTIVE], key=lambda code: hashlib.sha256((pool.SEED+'|'+code).encode()).hexdigest())
    contract = pool.build_contract(master_sha256=pool.file_hash(base/'master.json'),
        calendar_sha256=pool.file_hash(base/'calendar.json'), instruments=members,
        sessions=BASE_DAYS, start=BASE_DAYS[0], end=BASE_DAYS[-1], feature_lookback_sessions=60)
    pool.write_json(base/'contract.json', contract)
    pool.write_json(base/'universe.json', {"instruments":members})
    pool.write_json(base/'SYNTHETIC_TEST_FIXTURE.json', {"not_production_data":True})
    for code in [STOCK, ACTIVE, ETF]:
        source = vendor(BASE_DAYS[:1] if code == STOCK else BASE_DAYS)
        for basis, flag in daily.KINDS:
            record = capture_partitioned(source, {"code":code,"fields":pool.FIELDS,
                "start_date":contract['start'],"end_date":contract['end'],"frequency":"d","adjustflag":flag},
                root=base,basis=basis)
            pool.write_json(base/'raw'/code/f'{basis}.json',record)
        (pool.materialize_benchmark(base) if code == ETF else pool.materialize_symbol(base,code))
    pool.seal_manifest(base)
    audit_dataset(base,minimum_instruments=2)
    legacy = tmp_path/'synthetic-legacy.json'
    pool.write_json(legacy,{"securities":[
        {"symbol":code[3:],"exchange":"SSE" if code.startswith('sh.') else "SZSE",
         "security_type":"ETF" if code==ETF else "STOCK","in_target":True}
        for code in [STOCK,ACTIVE,ETF]]})
    cache = tmp_path/'synthetic-fresh-metadata'
    fresh = scoped_master(cache)
    daily.initialize_extension(base_root=base,output_root=root,legacy_catalogue_path=legacy,
        master_record=fresh,calendar_record=calendar(NEW_DAYS[-1],NEW_DAYS),end=NEW_DAYS[-1],
        base_manifest_sha256=pool.file_hash(base/'manifest.json'),
        base_acceptance_sha256=pool.file_hash(base/'quality-acceptance.json'))
    for fragment in fresh['fragments']:
        daily.copy_exact(cache/fragment['path'],root/fragment['path'],
                         {key:fragment[key] for key in ('bytes','sha256')})
    manifest = pool.read_json(base/'manifest.json')
    policy = {'schema':retired.SCHEMA,'state':'FROZEN','synthetic_fixture':True,
        'service_root':str(service.resolve()),'refresh_year':2026,'target_days':[NEW_DAYS[-1]],
        'retired_metadata':{STOCK:{'ipoDate':'1999-11-10','outDate':OUT}},
        'initial_accepted_base':{'start':contract['start'],'end':contract['end'],
            'dataset_id':contract['dataset_id'],'members_sha256':pool.digest(sorted(members))},
        'historical_fragment_pins':{name:pin for name,pin in manifest['files'].items()
            if name.startswith('fragments/'+STOCK+'/') and not name.endswith('/2026.json')},
        'empty_anchor_verified':False,'live_trading_enabled':False,'paper_authority':False,
        'historical_pit_certified':False}
    path = tmp_path/'synthetic-frozen-policy.json';pool.write_json(path,policy)
    pool.write_json(service/'config.json',{'minimum_current_observation_fraction':.99})
    return {'base':base,'root':root,'service':service,'policy':policy,'path':path,
            'sha':pool.file_hash(path),'source':vendor([])}


def extend(case, **changes):
    return retired.extend_symbol(case['root'],STOCK,policy_path=case['path'],policy_sha256=case['sha'],
        capture_partitioned=capture_partitioned,vendor=case['source'],maximum_attempts=3,**changes)


def test_retired_reuses_pinned_history_with_only_fresh_year_empty_queries(case):
    before = {name:(case['base']/name).read_bytes() for name in case['policy']['historical_fragment_pins']}
    result = extend(case)
    assert result['state']=='SUCCEEDED',result
    assert result['source_policy']==retired.POLICY and result['overlap_exact'] is False
    assert result['empty_anchor_verified'] is False
    assert not result['retired_history_reuse_proof']['price_basis_continuity_claimed']
    assert len(case['source'].calls)==2 and all(call['start_date']=='2026-01-01' for call in case['source'].calls)
    assert all(call['end_date']==NEW_DAYS[-1] for call in case['source'].calls)
    assert result['new_session_rows']=={'raw':0,'hfq':0}
    for name,raw in before.items():
        assert (case['base']/name).read_bytes()==(case['root']/name).read_bytes()==raw
    rows = pq.read_table(case['root']/'daily'/f'{STOCK}.parquet').to_pylist()
    for row in rows[-2:]:
        assert not row['candidate'] and not row['score_eligible'] and not row['buy_eligible']
        assert row['label'] is None and row['open'] is None
    supplement = retired.verify_version(case['root'],case['path'],case['sha'])
    assert supplement['codes']==[STOCK] and not supplement['full_qa_accepted']


def test_duplicate_success_never_queries_or_overwrites(case):
    first=extend(case);raw=(case['root']/f'symbol-attempts/{STOCK}/001.json').read_bytes()
    assert extend(case)==first and len(case['source'].calls)==2
    assert (case['root']/f'symbol-attempts/{STOCK}/001.json').read_bytes()==raw


@pytest.mark.parametrize('damage',['metadata','history','policy','live'])
def test_drift_rejected_before_any_vendor_request(case,damage,monkeypatch):
    if damage=='metadata':
        path=case['root']/'master.json';value=pool.read_json(path)
        next(row for row in value['rows'] if row['code']==STOCK)['outDate']='2024-01-01';tamper(path,value)
    elif damage=='history':
        path=case['base']/next(iter(case['policy']['historical_fragment_pins']))
        path.write_bytes(path.read_bytes()+b' ')
    elif damage=='policy':
        case['path'].write_bytes(case['path'].read_bytes()+b' ')
    else:monkeypatch.setenv('LIVE_TRADING_ENABLED','true')
    if damage in ('policy','live'):
        with pytest.raises(ValueError):extend(case)
    else:assert extend(case)['state']=='FAILED'
    assert case['source'].calls==[]


def test_unexpected_new_year_quote_is_not_filled_or_committed(case):
    case['source']=vendor([NEW_DAYS[-1]])
    result=extend(case)
    assert result['state']=='FAILED' and result['error_code']=='RETIRED_FORWARD_UNEXPECTED_NEW_YEAR_QUOTE'
    assert not (case['root']/'raw'/STOCK/'raw.json').exists()
    assert not (case['root']/'daily'/f'{STOCK}.parquet').exists()
    assert len(case['source'].calls)==2


def test_three_failures_retained_without_fourth_attempt_or_secret_text(case):
    case['source']=vendor([],fail=STOCK)
    receipts=[extend(case) for _ in range(3)]
    assert all(row['state']=='FAILED' for row in receipts)
    assert 'private-value' not in str(receipts)
    before={p.name:p.read_bytes() for p in (case['root']/'symbol-attempts'/STOCK).glob('*.json')}
    with pytest.raises(ValueError,match='ATTEMPTS_EXHAUSTED'):extend(case)
    assert len(case['source'].calls)==3
    assert before=={p.name:p.read_bytes() for p in (case['root']/'symbol-attempts'/STOCK).glob('*.json')}


def test_proof_tampering_rejected(case):
    assert extend(case)['state']=='SUCCEEDED'
    path=case['root']/f'symbol-attempts/{STOCK}/001.json'
    value=pool.read_json(path);value['retired_history_reuse_proof']['price_basis_continuity_claimed']=True
    tamper(path,value)
    with pytest.raises(ValueError,match='PROVENANCE_CHANGED'):
        retired.verify_version(case['root'],case['path'],case['sha'])


def test_new_policy_uses_physical_checkpoints_and_unchanged_native_progress_checks(case):
    from scripts import run_unified_daily_service as scheduler
    assert extend(case)['state']=='SUCCEEDED'
    service=object.__new__(scheduler.Service)
    service.root=case['service'];service.config={'max_attempts_per_symbol':3}
    service.state={'targets':{NEW_DAYS[-1]:{}}}
    native=service.collection_checkpoint
    with retired.checkpoint_context(service,case['path'],case['sha']):
        checkpoint=service.collection_checkpoint(NEW_DAYS[-1])
        assert set(checkpoint['completed'])=={STOCK} and checkpoint['total']==3
        result={**daily.extension_progress(case['root'],maximum_attempts=3),'target_day':NEW_DAYS[-1]}
        assert service.checkpoint_progress(NEW_DAYS[-1],None,checkpoint,result)
        assert service.state['targets'][NEW_DAYS[-1]]['symbol_checkpoint']['completed']==1
        receipt=case['root']/f'symbol-attempts/{STOCK}/001.json'
        value=pool.read_json(receipt);value['retired_history_reuse_proof']['policy_sha256']='0'*64
        tamper(receipt,value)
        with pytest.raises(ValueError,match='PROVENANCE_CHANGED'):
            service.collection_checkpoint(NEW_DAYS[-1])
    assert service.collection_checkpoint==native


@pytest.mark.skipif(os.name == 'nt', reason='Unchanged native auditor requires Linux directory fsync')
def test_unchanged_native_auditor_follows_supplement_and_checks_real_materialized_rows(case):
    assert extend(case)['state']=='SUCCEEDED'
    with retired.collector_context(case['root'],case['path'],case['sha']):
        for code in (ACTIVE,ETF):
            result=daily.extend_symbol(case['root'],code,capture_partitioned=capture_partitioned,
                                       vendor=vendor(NEW_DAYS),maximum_attempts=3)
            assert result['state']=='SUCCEEDED' and result['source_policy']=='VERIFIED_ANNUAL_REUSE'
    assert daily.extend_symbol is retired.NATIVE_EXTEND
    assert daily.seal_extension(case['root'],maximum_attempts=3)['status']=='READY_FOR_AUDIT'
    assert not retired.verify_version(case['root'],case['path'],case['sha'])['full_qa_accepted']
    result=native_audit.audit_version(case['service'],NEW_DAYS[-1],'a'*32)
    assert result['status']=='QUALIFIED'
    strict=pool.read_json(case['service']/'audit-attempts'/('a'*32)/'strict-result.json')
    assert strict['state']=='PASSED' and strict['rows_checked']==len(NEW_DAYS)*2
    assert not (case['service']/'public/current.json').exists()
