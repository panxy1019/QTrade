"""Official-query date attribution on explicitly synthetic original responses."""
from copy import deepcopy
import json
import shutil
import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.observed_sources import ObservedPublicationEvidence
from test_personal_observed_sources import CAPTURE,MODE,files,write_json,historical_actions
from test_personal_corporate_actions import DAYS

QUERY='https://www.cninfo.com.cn/new/hisAnnouncement/query'
ADJUNCT='finalpage/2026-06-16/1234567890.PDF'
NOTICE='https://static.cninfo.com.cn/'+ADJUNCT
METHOD='CNINFO_OFFICIAL_QUERY_RETROSPECTIVE_ATTRIBUTION'


def query_bundle(tmp_path):
    root=tmp_path/'query-publication';root.mkdir()
    (root/'notice.pdf').write_bytes(b'%PDF-1.4\nSYNTHETIC_PUBLICATION_NOT_MARKET_DATA\n')
    query={'announcements':[dict(secCode='600000',announcementId='1234567890',
        announcementTime=1781539200000,adjunctUrl=ADJUNCT,announcementTitle='SYNTHETIC SOFTWARE NOTICE')]}
    write_json(root/'query.json',query)
    receipts=[]
    for name,url in [('query.json',QUERY),('notice.pdf',NOTICE)]:
        receipts.append(dict(request_url=url,query_started_at='2026-11-06T23:51:02+00:00',
            system_observed_at=CAPTURE,path=name,transport='SYNTHETIC_VERIFIED_TRANSPORT_FIXTURE',
            exit_code=0,tls_verification_disabled=False,transport_receipt=['200','0',url,str((root/name).stat().st_size)],
            historical_system_availability_proved=False,personal_economic_admission=False,
            sha256=file_hash(root/name),bytes=(root/name).stat().st_size))
    receipts[0].update(request_method='POST',request_form=dict(pageNum='1',pageSize='30',column='sse',
        tabName='fulltext',searchkey='600000',seDate='2026-06-01~2026-06-30'))
    write_json(root/'capture.json',receipts)
    value=dict(schema_version='qtrade.personal-observed-publication.v2',purpose=MODE,
        files=files(root,['query.json','notice.pdf','capture.json']),entries=[dict(publication_id='issuer-date',
            method=METHOD,index_source='query.json',notice_source='notice.pdf',capture_receipt='capture.json',
            index_url=QUERY,notice_url=NOTICE,stock_code='600000',announcement_id='1234567890')])
    path=root/'publication-evidence.json';write_json(path,value)
    return path,value,query,receipts


def repin(path,value,query,receipts):
    root=path.parent;write_json(root/'query.json',query)
    for row in receipts:
        p=root/row['path'];row.update(sha256=file_hash(p),bytes=p.stat().st_size)
        row['transport_receipt'][3]=str(p.stat().st_size)
    write_json(root/'capture.json',receipts)
    value['files']=files(root,['query.json','notice.pdf','capture.json']);write_json(path,value)


def test_official_query_binds_stock_notice_and_shanghai_date_without_inventing_exact_public_time(tmp_path):
    path,_,_,_=query_bundle(tmp_path)
    publication=ObservedPublicationEvidence(path.parent,file_hash(path)).entries['issuer-date']
    # This timestamp is June15 UTC, June16 Shanghai; the expected date is literal.
    assert publication.publication_by_date=='2026-06-16'
    assert publication.publication_upper_bound=='2026-06-16T23:59:59.999999+08:00'
    assert publication.notice_observed_at==publication.index_observed_at==CAPTURE
    assert publication.first_public_at is None and publication.historical_system_availability_proved is False


@pytest.mark.parametrize('change',['stock','id','link','path_escape','foreign_authority','timestamp_type',
    'date_path_mismatch','duplicate_notice','missing_method','method','form_missing','form_range','form_column',
    'request_url','tls','invented_public','old_schema','wrong_exchange'])
def test_ambiguous_or_unbound_query_and_capture_cannot_become_action_authority(tmp_path,change):
    path,value,query,receipts=query_bundle(tmp_path);row=query['announcements'][0]
    if change=='stock':row['secCode']='600001'
    elif change=='id':row['announcementId']='9999999999'
    elif change=='link':row['adjunctUrl']=ADJUNCT.replace('1234567890','9999999999')
    elif change=='path_escape':row['adjunctUrl']='finalpage/2026-06-16/../1234567890.PDF'
    elif change=='foreign_authority':value['entries'][0]['notice_url']='https://other.example/'+ADJUNCT
    elif change=='timestamp_type':row['announcementTime']=True
    elif change=='date_path_mismatch':row['announcementTime']+=24*3600*1000
    elif change=='duplicate_notice':query['announcements'].append(deepcopy(row))
    elif change=='missing_method':receipts[0].pop('request_method')
    elif change=='method':receipts[0]['request_method']='GET'
    elif change=='form_missing':receipts[0]['request_form'].pop('seDate')
    elif change=='form_range':receipts[0]['request_form']['seDate']='2026-07-01~2026-07-31'
    elif change=='form_column':receipts[0]['request_form']['column']='other'
    elif change=='request_url':receipts[0]['request_url']='https://other.example/query'
    elif change=='tls':receipts[1]['tls_verification_disabled']=True
    elif change=='invented_public':value['entries'][0]['first_public_at']='2026-06-16T00:00:00+08:00'
    elif change=='wrong_exchange':receipts[0]['request_form']['column']='szse'
    else:value['schema_version']='qtrade.personal-observed-publication.v1'
    repin(path,value,query,receipts)
    with pytest.raises(ValueError):ObservedPublicationEvidence(path.parent,file_hash(path))


def test_query_date_flows_into_existing_v4_actions_without_changing_strict_action_versions(tmp_path):
    path,value,_,_=query_bundle(tmp_path)
    actions,body=historical_actions(tmp_path)
    shutil.copytree(path.parent,actions.parent/'query-publication')
    (actions.parent/'announcement.txt').write_bytes((path.parent/'notice.pdf').read_bytes())
    body['publication_evidence']['sha256']=file_hash(path)
    body['publication_evidence']['root']='query-publication'
    body['files']=files(actions.parent,['announcement.txt']);write_json(actions,body)
    from qtrade.research.personal.corporate_actions import ActionEvidence
    evidence=ActionEvidence(actions.parent,file_hash(actions),DAYS)
    assert evidence.information_mode==MODE and evidence.events[0].publication.publication_by_date=='2026-06-16'
    assert evidence.events[0].first_public_at is evidence.events[0].vendor_published_at is None
    assert evidence.events[0].system_observed_at==CAPTURE


def test_verified_query_for_one_stock_cannot_authorize_a_different_event_instrument(tmp_path):
    path,_,_,_=query_bundle(tmp_path)
    actions,body=historical_actions(tmp_path)
    shutil.copytree(path.parent,actions.parent/'query-publication')
    (actions.parent/'announcement.txt').write_bytes((path.parent/'notice.pdf').read_bytes())
    body['publication_evidence']={'root':'query-publication','sha256':file_hash(path)}
    body['files']=files(actions.parent,['announcement.txt']);body['events'][0]['instrument']='SH600001'
    write_json(actions,body)
    from qtrade.research.personal.corporate_actions import ActionEvidence
    with pytest.raises(ValueError,match='PUBLICATION.*INSTRUMENT'):
        ActionEvidence(actions.parent,file_hash(actions),DAYS)


def test_changed_raw_query_bytes_after_loading_reject_before_use(tmp_path):
    path,_,_,_=query_bundle(tmp_path);publication=ObservedPublicationEvidence(path.parent,file_hash(path))
    with (path.parent/'query.json').open('ab') as stream:stream.write(b' ')
    with pytest.raises(ValueError):publication.verify_unchanged()


@pytest.mark.parametrize('document',['query','capture'])
def test_duplicate_json_fields_cannot_choose_a_preferred_stock_or_request_method(tmp_path,document):
    path,value,query,receipts=query_bundle(tmp_path);root=path.parent
    if document=='query':
        raw=json.dumps(query).replace('"secCode": "600000"','"secCode": "600001", "secCode": "600000"',1)
        (root/'query.json').write_text(raw,encoding='utf-8')
        receipts[0].update(sha256=file_hash(root/'query.json'),bytes=(root/'query.json').stat().st_size)
        receipts[0]['transport_receipt'][3]=str(receipts[0]['bytes'])
        write_json(root/'capture.json',receipts)
    else:
        raw=json.dumps(receipts).replace('"request_method": "POST"','"request_method": "GET", "request_method": "POST"',1)
        (root/'capture.json').write_text(raw,encoding='utf-8')
    value['files']=files(root,['query.json','notice.pdf','capture.json']);write_json(path,value)
    with pytest.raises(ValueError,match='DUPLICATE'):
        ObservedPublicationEvidence(root,file_hash(path))
