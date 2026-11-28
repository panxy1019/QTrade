"""Retrospective source attribution must never fabricate historical capture."""
from copy import deepcopy
import json
import pytest

from qtrade.research.data_versions import file_hash
from test_personal_corporate_actions import DAYS,BASIS,bundle,cash_event
from test_personal_native_execution import market as market,native as native

MODE='PREVIOUSLY_OBSERVED_HISTORY_RESEARCH_SCENARIO'
INDEX='https://issuer.example/reports/index.html'
NOTICE='https://issuer.example/reports/notice.pdf'
CAPTURE='2026-11-06T23:51:03+00:00'

def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')
def files(root,names):return {n:{'sha256':file_hash(root/n),'bytes':(root/n).stat().st_size} for n in names}

def publication_bundle(tmp_path,*,date='2026-10-29'):
    root=tmp_path/'publication';root.mkdir()
    (root/'index.html').write_text('<ul><li><a href="notice.pdf">Distribution notice</a>'
        '<span class="c_date">'+date+'</span></li></ul>',encoding='utf-8')
    (root/'notice.pdf').write_bytes(b'%PDF-1.4\nSYNTHETIC_SOURCE_NOT_A_MARKET_ADMISSION\n')
    receipts=[]
    for name,url in [('index.html',INDEX),('notice.pdf',NOTICE)]:
        receipts.append(dict(request_url=url,query_started_at='2026-11-06T23:51:02+00:00',
            system_observed_at=CAPTURE,path=name,transport='curl Schannel certificate verification, TLS1.2, HTTP1.1',
            exit_code=0,tls_verification_disabled=False,transport_receipt=['200','0',url,str((root/name).stat().st_size)],
            historical_system_availability_proved=False,personal_economic_admission=False,
            sha256=file_hash(root/name),bytes=(root/name).stat().st_size))
    write_json(root/'capture.json',receipts)
    value=dict(schema_version='qtrade.personal-observed-publication.v1',purpose=MODE,
        files=files(root,['index.html','notice.pdf','capture.json']),
        entries=[dict(publication_id='issuer-date',method='ISSUER_INDEX_DATED_LINK_RETROSPECTIVE_ATTRIBUTION',
            index_source='index.html',notice_source='notice.pdf',capture_receipt='capture.json',index_url=INDEX,notice_url=NOTICE)])
    path=root/'publication-evidence.json';write_json(path,value)
    return path,value

def load(path):
    from qtrade.research.personal.observed_sources import ObservedPublicationEvidence
    return ObservedPublicationEvidence(path.parent,file_hash(path))

def repin(path,value):
    value['files']=files(path.parent,list(value['files']));write_json(path,value)

def test_publication_attribution_and_actual_capture_are_separate_without_first_public_invention(tmp_path):
    path,_=publication_bundle(tmp_path);source=load(path);p=source.entries['issuer-date']
    assert p.publication_by_date=='2026-10-29'
    assert p.publication_upper_bound=='2026-10-29T23:59:59.999999+08:00'
    assert p.notice_observed_at==p.index_observed_at==CAPTURE
    assert p.first_public_at is None and p.historical_system_availability_proved is False
    assert p.information_mode==MODE

@pytest.mark.parametrize('change',['transport','url','hash','clock','duplicate','wrong_link','future','unknown_field','tls'])
def test_incomplete_or_ambiguous_source_does_not_become_a_publication_bound(tmp_path,change):
    path,value=publication_bundle(tmp_path);root=path.parent
    receipts=json.loads((root/'capture.json').read_text(encoding='utf-8'))
    if change=='transport':receipts[0]['transport_receipt'][0]='503'
    elif change=='url':receipts[1]['transport_receipt'][2]='https://other.example/notice.pdf'
    elif change=='hash':receipts[1]['sha256']='a'*64
    elif change=='clock':receipts[0]['system_observed_at']='2020-01-01T00:00:00+00:00'
    elif change=='tls':receipts[0]['tls_verification_disabled']=True
    elif change=='unknown_field':value['entries'][0]['first_public_at']='2026-10-29T00:00:00+08:00'
    else:
        text=(root/'index.html').read_text(encoding='utf-8')
        if change=='duplicate':text=text.replace('</ul>',text[text.index('<li>'):text.index('</li>')+5]+'</ul>')
        elif change=='wrong_link':text=text.replace('notice.pdf','other.pdf')
        else:text=text.replace('2026-10-29','2030-01-01')
        (root/'index.html').write_text(text,encoding='utf-8')
        receipts[0].update(sha256=file_hash(root/'index.html'),bytes=(root/'index.html').stat().st_size)
        receipts[0]['transport_receipt'][3]=str((root/'index.html').stat().st_size)
    write_json(root/'capture.json',receipts);repin(path,value)
    with pytest.raises(ValueError):load(path)

def historical_actions(tmp_path,*,date='2026-10-29'):
    publication,_=publication_bundle(tmp_path,date=date)
    book=bundle(tmp_path,[cash_event()]);path=book.evidence.path
    value=json.loads(path.read_text(encoding='utf-8'))
    raw=publication.parent/'notice.pdf';(path.parent/'announcement.txt').write_bytes(raw.read_bytes())
    value.update(schema_version='qtrade.personal-corporate-actions.v4',purpose=MODE,
        distributions=[],references=[dict(reference_id='ordinary-explicit',event_ids=['dividend-1'],
            basis='SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE',participating_raw_shares=100,total_issued_raw_shares=100,
            cash_per_total_issued_share='1',share_multiplier='1',coefficient_rounding='HALF_UP_DECIMAL_PLACES',
            coefficient_decimal_places=0,reference_price_rounding='HALF_UP_FEN',source='announcement.txt')],
        publication_evidence={'root':'../publication','sha256':file_hash(publication)})
    # Evidence paths stay beneath the action root; no path escape is admitted.
    import shutil
    shutil.copytree(publication.parent,path.parent/'publication')
    value['publication_evidence']['root']='publication'
    value['events'][0].update(first_public_at=None,vendor_published_at=None,system_observed_at=CAPTURE,publication_id='issuer-date')
    value['files']=files(path.parent,['announcement.txt']);write_json(path,value)
    return path,value

def load_actions(path):
    from qtrade.research.personal.corporate_actions import ActionEvidence
    return ActionEvidence(path.parent,file_hash(path),DAYS)

def test_v4_actions_use_explicit_attributed_history_without_weakening_strict_versions(tmp_path):
    path,value=historical_actions(tmp_path);evidence=load_actions(path)
    event=evidence.events[0];event.validate(DAYS)
    assert event.first_public_at is event.vendor_published_at is None
    assert event.system_observed_at==CAPTURE and evidence.information_mode==MODE
    assert evidence.publications.entries[event.publication_id].publication_by_date=='2026-10-29'
    for version in ['v1','v2','v3']:
        old=deepcopy(value);old['schema_version']='qtrade.personal-corporate-actions.'+version
        old['purpose']='SOFTWARE_VALIDATION_ONLY';old.pop('publication_evidence')
        old['events'][0].pop('publication_id')
        if version=='v1':old.pop('distributions');old.pop('references')
        elif version=='v2':old.pop('references');old['distributions']=[{}]
        write_json(path,old)
        with pytest.raises(ValueError,match='ACTION_AVAILABILITY|AUDIT_CLOCK'):load_actions(path)

@pytest.mark.parametrize('change',['unknown_publication','wrong_observation','wrong_source','invented_public','escape','same_day'])
def test_v4_event_cannot_launder_source_clock_or_unsafe_publication_bound(tmp_path,change):
    path,value=historical_actions(tmp_path,date=DAYS[0] if change=='same_day' else '2026-10-29')
    event=value['events'][0]
    if change=='unknown_publication':event['publication_id']='unknown'
    elif change=='wrong_observation':event['system_observed_at']='2025-01-01T00:00:00+00:00'
    elif change=='wrong_source':
        (path.parent/'announcement.txt').write_bytes(b'%PDF-1.4\nOTHER SOURCE');value['files']=files(path.parent,['announcement.txt'])
    elif change=='invented_public':event['first_public_at']='2026-10-29T10:00:00+08:00'
    elif change=='escape':value['publication_evidence']['root']='../publication'
    write_json(path,value)
    with pytest.raises(ValueError):load_actions(path)

def test_source_tamper_after_admission_cannot_partially_mutate_entitlements(tmp_path):
    from qtrade.research.personal.corporate_actions import EntitlementBook
    path,_=historical_actions(tmp_path);evidence=load_actions(path)
    book=EntitlementBook(evidence,DAYS,price_basis=BASIS)
    index=path.parent/'publication/index.html';index.write_bytes(index.read_bytes()+b' altered')
    with pytest.raises(ValueError):book.begin_session(DAYS[0])
    assert book.opened==set() and book.credited==set() and book.entitlements=={}

def test_duplicate_capture_fields_do_not_choose_a_preferred_transport_result(tmp_path):
    path,value=publication_bundle(tmp_path)
    receipt=path.parent/'capture.json'
    raw=receipt.read_text(encoding='utf-8').replace('"exit_code": 0','"exit_code": 1, "exit_code": 0',1)
    receipt.write_text(raw,encoding='utf-8');repin(path,value)
    with pytest.raises(ValueError,match='DUPLICATE'):
        load(path)


@pytest.mark.parametrize('change',['base','nested_date','duplicate_href','duplicate_class'])
def test_directory_markup_cannot_bind_an_ambiguous_date_to_a_different_notice(tmp_path,change):
    path,value=historical_actions(tmp_path);pub=path.parent/'publication'
    index=pub/'index.html';text=index.read_text(encoding='utf-8')
    if change=='base':text='<base href="https://issuer.example/other/">'+text
    elif change=='nested_date':text=text.replace('<span class="c_date">2026-10-29</span>',
        '<span class="c_date">2026-11-02<span class="c_date">2026-10-29</span></span>')
    elif change=='duplicate_href':text=text.replace('href="notice.pdf"','href="other.pdf" href="notice.pdf"')
    else:text=text.replace('class="c_date"','class="not-a-date" class="c_date"')
    index.write_text(text,encoding='utf-8')
    receipts=json.loads((pub/'capture.json').read_text(encoding='utf-8'))
    receipts[0].update(sha256=file_hash(index),bytes=index.stat().st_size)
    receipts[0]['transport_receipt'][3]=str(index.stat().st_size);write_json(pub/'capture.json',receipts)
    p=pub/'publication-evidence.json';document=json.loads(p.read_text(encoding='utf-8'));repin(p,document)
    value['publication_evidence']['sha256']=file_hash(p);write_json(path,value)
    with pytest.raises(ValueError,match='OBSERVED_.*(BASE|DATE|ATTRIBUTE)'):
        load_actions(path)


def test_v4_native_cash_and_account_scope_reuse_actual_rights_without_history_capture_claim(tmp_path):
    pytest.importorskip('qlib')
    from qtrade.research.personal.corporate_actions import EntitlementBook
    from qtrade.research.personal.native_actions import NativeRawPosition,NativeActionBridge
    from qtrade.research.personal.exchange import native_source_fingerprint,FifoLedger
    from qtrade.research.personal.account_scope import flat_account_view
    path,_=historical_actions(tmp_path);evidence=load_actions(path)
    empty=flat_account_view(evidence,DAYS,DAYS[3:]);assert empty.events==empty.references==()
    ledger=FifoLedger(DAYS);ledger.fill('SH600000',1,100,DAYS[0],1.0)
    position=NativeRawPosition(cash=29000,position_dict={'SH600000':{'amount':100,'price':10.0}})
    bridge=NativeActionBridge(position,EntitlementBook(evidence,DAYS,price_basis=BASIS),
        native_source_fingerprint(),quote_basis=BASIS,ledger=ledger)
    for day in DAYS[:4]:
        receipt=bridge.begin_session(day);bridge.record_close(day)
    assert position.get_cash()==29080 and position.dividend_receivable_cny==0
    assert receipt['personal_economic_admission'] is False


def test_v4_continuous_native_account_records_source_mode_and_independent_accounting(tmp_path,market):
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.exchange import native_source_fingerprint
    from qtrade.research.personal.portfolio import run_personal_portfolio
    from test_personal_contract import software_contract
    codes=[f'SH60000{i}' for i in range(7)]
    overrides={(code,offset,'factor'):1.0 for code in codes for offset in range(25)}
    overrides.update({('SH600000',offset,field):19.0 for offset in range(3,25) for field in ['open','high','low','close','vwap']})
    case=market(overrides);path,value=historical_actions(tmp_path,date='2023-12-29')
    value['events'][0].update(record_session=case.sessions[2],ex_session=case.sessions[3],credit_session=case.sessions[5])
    write_json(path,value);evidence=ActionEvidence(path.parent,file_hash(path),case.sessions)
    result=run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,execution_sessions=case.sessions[1:13],
        instruments=case.codes,quotes=case.quotes,scores=case.scores,eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=case.root/'native-output',
        action_evidence=evidence)
    assert result['continuous_native_backtest_calls']==1 and result['cash_shares_nav_cost_turnover_reconciled'] is True
    assert result['corporate_action_information_mode']==MODE and result['historical_pit_certified'] is False
    ledger=json.loads((case.root/'native-output/accounting.json').read_text())
    assert ledger['cash_shares_nav_cost_turnover_reconciled'] is True
    assert float(ledger['total_cash_dividend_credits'])>0
