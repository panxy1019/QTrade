"""Retrospective issuer attribution, separately pinned from actual capture clocks.

The date is extracted from a retained issuer index's dated link. It is an
attribution under an observed-history scenario, never proof that the page or
our system had this information historically, or an exact first-public time.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime,timedelta,timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urljoin,urlsplit

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path,read_json
from qtrade.research.unified_research_data import _pinned
from .data_audit import _relative,canonical_day,clock
from .fees import require

MODE='PREVIOUSLY_OBSERVED_HISTORY_RESEARCH_SCENARIO'
METHOD='ISSUER_INDEX_DATED_LINK_RETROSPECTIVE_ATTRIBUTION'
CNINFO_METHOD='CNINFO_OFFICIAL_QUERY_RETROSPECTIVE_ATTRIBUTION'
CNINFO_QUERY='https://www.cninfo.com.cn/new/hisAnnouncement/query'
CNINFO_FILES='https://static.cninfo.com.cn/'
CAPTURE_FIELDS={'request_url','query_started_at','system_observed_at','path','transport','exit_code',
    'tls_verification_disabled','transport_receipt','historical_system_availability_proved',
    'personal_economic_admission','sha256','bytes'}


@dataclass(frozen=True)
class ObservedPublication:
    publication_id: str
    publication_by_date: str
    publication_upper_bound: str
    notice_observed_at: str
    index_observed_at: str
    notice_sha256: str
    notice_bytes: int
    information_mode: str=MODE
    first_public_at: None=None
    historical_system_availability_proved: bool=False
    instrument: str | None=None


class _DatedLinks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack=[];self.rows=[]

    def handle_starttag(self,tag,attrs):
        require(len(attrs)==len({name for name,_ in attrs}),'OBSERVED_DUPLICATE_HTML_ATTRIBUTE')
        require(tag!='base','OBSERVED_HTML_BASE_UNSUPPORTED')
        require(not self.stack or self.stack[-1]['date'] is None,'OBSERVED_NESTED_DATE_MARKUP')
        attrs=dict(attrs)
        if tag=='li':self.stack.append({'links':[],'dates':[],'date':None})
        elif self.stack and tag=='a' and 'href' in attrs:self.stack[-1]['links'].append(attrs['href'])
        elif self.stack and tag=='span' and 'c_date' in attrs.get('class','').split():self.stack[-1]['date']=[]

    def handle_data(self,data):
        if self.stack and self.stack[-1]['date'] is not None:self.stack[-1]['date'].append(data)

    def handle_endtag(self,tag):
        if not self.stack:return
        require(self.stack[-1]['date'] is None or tag=='span','OBSERVED_DATE_TAG_MISMATCH')
        if tag=='span' and self.stack[-1]['date'] is not None:
            self.stack[-1]['dates'].append(''.join(self.stack[-1]['date']).strip());self.stack[-1]['date']=None
        elif tag=='li':self.rows.append(self.stack.pop())


def _https(value: Any) -> str:
    require(type(value) is str,'OBSERVED_SOURCE_URL')
    url=urlsplit(value)
    require(url.scheme=='https' and bool(url.hostname) and url.username is url.password is None and
            not url.fragment and url.geturl()==value,'OBSERVED_SOURCE_URL')
    return url.hostname


class ObservedPublicationEvidence:
    def __init__(self,root: Path,expected_sha256: str):
        self.root=plain_path(root);self.path=self.root/'publication-evidence.json'
        require(file_hash(self.path)==expected_sha256,'OBSERVED_PUBLICATION_PIN')
        self.expected_sha256=expected_sha256
        value=read_json(self.path)
        require(type(value) is dict and set(value)=={'schema_version','purpose','files','entries'} and
                value['schema_version'] in {'qtrade.personal-observed-publication.v1','qtrade.personal-observed-publication.v2'} and value['purpose']==MODE and
                type(value['files']) is dict and type(value['entries']) is list and bool(value['entries']),
                'OBSERVED_PUBLICATION_DOCUMENT')
        query_mode=value['schema_version']=='qtrade.personal-observed-publication.v2'
        self.files=value['files'];self.entries={};used=set()
        for name in self.files:
            _relative(name);plain_path(_pinned(self.root,name,self.files))
        for item in value['entries']:
            require(type(item) is dict and set(item)=={'publication_id','method','index_source','notice_source',
                'capture_receipt','index_url','notice_url'}|({'stock_code','announcement_id'} if query_mode else set()) and
                item['method']==(CNINFO_METHOD if query_mode else METHOD) and
                type(item['publication_id']) is str and bool(item['publication_id'].strip()) and
                item['publication_id'] not in self.entries,'OBSERVED_PUBLICATION_ENTRY')
            if query_mode:
                _https(item['index_url']);_https(item['notice_url'])
                require(item['index_url']==CNINFO_QUERY and item['notice_url'].startswith(CNINFO_FILES),
                        'OBSERVED_CNINFO_AUTHORITY')
            else:require(_https(item['index_url'])==_https(item['notice_url']),'OBSERVED_ISSUER_AUTHORITY')
            names=[item[k] for k in ('index_source','notice_source','capture_receipt')]
            require(len(set(names))==3 and all(name in self.files for name in names),'OBSERVED_PUBLICATION_FILES')
            used.update(names)
            if query_mode:
                query_capture=self._receipt(item['capture_receipt'],item['index_source'],item['index_url'],post=True)
                index_capture=query_capture['system_observed_at']
                day=self._cninfo_day(item,query_capture['request_form'])
            else:
                index_capture=self._capture(item['capture_receipt'],item['index_source'],item['index_url'])
                parser=_DatedLinks()
                parser.feed((self.root/item['index_source']).read_text(encoding='utf-8'));parser.close()
                matches=[row for row in parser.rows if any(urljoin(item['index_url'],link)==item['notice_url'] for link in row['links'])]
                require(len(matches)==1 and len(matches[0]['dates'])==1 and len(matches[0]['links'])==1,
                        'OBSERVED_DATED_LINK_AMBIGUOUS_OR_MISSING')
                day=canonical_day(matches[0]['dates'][0])
            notice_capture=self._capture(item['capture_receipt'],item['notice_source'],item['notice_url'])
            upper=day+'T23:59:59.999999+08:00'
            require(clock(upper)<=clock(index_capture) and clock(upper)<=clock(notice_capture),
                    'OBSERVED_PUBLICATION_AFTER_CAPTURE')
            pin=self.files[item['notice_source']]
            self.entries[item['publication_id']]=ObservedPublication(item['publication_id'],day,upper,
                notice_capture,index_capture,pin['sha256'],pin['bytes'],
                instrument=(('SH' if query_capture['request_form']['column']=='sse' else 'SZ')+item['stock_code'])
                    if query_mode else None)
        require(used==set(self.files),'OBSERVED_UNREFERENCED_FILE')
        self.verify_unchanged()

    def _capture(self,receipt_name: str,name: str,url: str) -> str:
        return self._receipt(receipt_name,name,url)['system_observed_at']

    def _receipt(self,receipt_name: str,name: str,url: str,*,post: bool=False) -> dict[str,Any]:
        def unique(items):
            require(len(items)==len(dict(items)),'OBSERVED_DUPLICATE_CAPTURE_FIELD')
            return dict(items)
        path=self.root/receipt_name
        require(path.stat().st_size<=64*1024**2,'OBSERVED_CAPTURE_SIZE')
        receipts=json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique)
        require(type(receipts) is list,'OBSERVED_CAPTURE_RECEIPTS')
        selected=[r for r in receipts if type(r) is dict and r.get('path')==name]
        require(len(selected)==1,'OBSERVED_CAPTURE_RECEIPT_BINDING')
        row=selected[0]
        request_fields={'request_method','request_form'} if post else set()
        require(CAPTURE_FIELDS|request_fields<=set(row)<=CAPTURE_FIELDS|request_fields|{'pdf_signature_valid','pdf_pages'} and
                row['request_url']==url and row['exit_code']==0 and type(row['exit_code']) is int and
                row['tls_verification_disabled'] is False and
                row['historical_system_availability_proved'] is row['personal_economic_admission'] is False and
                type(row['transport']) is str and bool(row['transport']) and
                row['sha256']==self.files[name]['sha256'] and type(row['bytes']) is int and
                row['bytes']==self.files[name]['bytes'] and
                row['transport_receipt']==['200','0',url,str(row['bytes'])],
                'OBSERVED_CAPTURE_NOT_VERIFIED')
        require(clock(row['query_started_at'])<=clock(row['system_observed_at']),'OBSERVED_CAPTURE_CLOCK_ORDER')
        if post:require(row['request_method']=='POST' and type(row['request_form']) is dict,'OBSERVED_CNINFO_REQUEST_FORM')
        return row

    def _cninfo_day(self,item: dict[str,Any],form: dict[str,Any]) -> str:
        require(type(item['stock_code']) is str and re.fullmatch(r'[0-9]{6}',item['stock_code']) is not None and
                type(item['announcement_id']) is str and re.fullmatch(r'[0-9]+',item['announcement_id']) is not None,
                'OBSERVED_CNINFO_SECURITY_OR_NOTICE')
        require(set(form)=={'pageNum','pageSize','column','tabName','searchkey','seDate'} and
                all(type(v) is str for v in form.values()) and
                re.fullmatch(r'[1-9][0-9]*',form['pageNum']) is not None and
                re.fullmatch(r'[1-9][0-9]*',form['pageSize']) is not None and
                form['column'] in {'sse','szse'} and form['tabName']=='fulltext' and bool(form['searchkey'].strip()),
                'OBSERVED_CNINFO_QUERY_FIELDS')
        require((item['stock_code'].startswith('6') and form['column']=='sse') or
                (item['stock_code'].startswith(('0','3')) and form['column']=='szse'),
                'OBSERVED_CNINFO_EXCHANGE_BINDING')
        dates=form['seDate'].split('~')
        require(len(dates)==2,'OBSERVED_CNINFO_QUERY_RANGE')
        start,end=[canonical_day(day) for day in dates]
        require(start<=end,'OBSERVED_CNINFO_QUERY_RANGE')
        path=self.root/item['index_source']
        require(path.stat().st_size<=64*1024**2,'OBSERVED_CNINFO_QUERY_SIZE')
        def unique(pairs):
            require(len(pairs)==len(dict(pairs)),'OBSERVED_CNINFO_DUPLICATE_FIELD')
            return dict(pairs)
        value=json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique)
        require(type(value) is dict and type(value.get('announcements')) is list,'OBSERVED_CNINFO_RESPONSE')
        matches=[row for row in value['announcements'] if type(row) is dict and row.get('announcementId')==item['announcement_id']]
        require(len(matches)==1,'OBSERVED_CNINFO_NOTICE_AMBIGUOUS_OR_MISSING')
        row=matches[0]
        require(row.get('secCode')==item['stock_code'] and type(row.get('adjunctUrl')) is str and
                re.fullmatch(r'finalpage/[0-9]{4}-[0-9]{2}-[0-9]{2}/'+item['announcement_id']+r'\.PDF',row['adjunctUrl']) is not None and
                item['notice_url']==CNINFO_FILES+row['adjunctUrl'] and type(row.get('announcementTime')) is int,
                'OBSERVED_CNINFO_NOTICE_BINDING')
        try:
            # Official query milliseconds denote the Shanghai disclosure date;
            # midnight is date metadata, never an asserted exact release clock.
            instant=datetime.fromtimestamp(row['announcementTime']/1000,timezone.utc)
            day=instant.astimezone(timezone(timedelta(hours=8))).date().isoformat()
        except (ValueError,OverflowError,OSError) as error:
            raise ValueError('PERSONAL_OBSERVED_CNINFO_DATE') from error
        require(day==canonical_day(row['adjunctUrl'].split('/')[1]) and start<=day<=end,
                'OBSERVED_CNINFO_DATE_BINDING')
        return day

    def verify_unchanged(self) -> None:
        require(file_hash(self.path)==self.expected_sha256,'OBSERVED_PUBLICATION_CHANGED')
        for name in self.files:plain_path(_pinned(self.root,name,self.files))
