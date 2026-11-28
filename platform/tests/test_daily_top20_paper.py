from datetime import UTC, datetime
from decimal import Decimal as D
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from qtrade.research import daily_top20_paper as paper


class Clock(datetime):
    current = datetime(2026,11,16,12,tzinfo=UTC)

    @classmethod
    def now(cls,tz=None):
        return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)


def check_observed_price_basis_continuity_and_unknown_marks():
    previous = {'raw_valid':True,'close':10,'hfq_close':20}
    current = {'raw_valid':True,'close':11,'hfq_close':22,'preclose':10}
    assert paper.observed_action_continuity(previous,current) is True
    assert paper.observed_action_continuity(previous,{**current,'preclose':9.9}) is False
    assert paper.observed_action_continuity(previous,{**current,'hfq_close':23}) is False
    assert paper.observed_action_continuity(previous,{**current,'hfq_close':float('nan')}) is None
    assert paper.observed_action_continuity(previous,{**current,'preclose':None}) is None
    assert paper.observed_action_continuity(previous,{**current,'hfq_close':None}) is None


def check_feature_history_uses_frozen_overlap_and_actual_future():
    training = pd.DataFrame([
        {'date':'2016-10-24','close':5.,'hfq_close':10.,'adjustment_valid':True},
        {'date':'2026-11-12','close':10.,'hfq_close':20.,'adjustment_valid':True},
        {'date':'2026-11-13','close':10.,'hfq_close':21.,'adjustment_valid':True},
    ])
    observed = pd.DataFrame([
        {'date':'2026-11-13','close':10.,'hfq_close':19.,'adjustment_valid':True},
        {'date':'2026-11-16','close':11.,'hfq_close':22.,'adjustment_valid':True},
        {'date':'2026-11-17','close':12.,'hfq_close':24.,'adjustment_valid':True},
    ])
    rows = paper.aligned_feature_history(training,observed,'2026-11-13','2026-11-16')
    assert rows['date'].tolist() == ['2016-10-24','2026-11-12','2026-11-13','2026-11-16']
    assert rows['hfq_close'].tolist() == [10.,20.,21.,22.]


def make_bundle(root, day, codes):
    root.mkdir()
    prior = {'2026-11-17':'2026-11-16','2026-11-18':'2026-11-17'}.get(day,'2026-11-13')
    files, daily_files, last_rows = {}, {}, {}
    for code in codes:
        symbol = code.replace('.','').upper()
        rows = [{'date':date,'instrument':code,'open':10.,'high':10.,'low':10.,'close':10.,
            'hfq_close':20.,'preclose':10.,'raw_valid':True,'adjustment_valid':True,
            'tradestatus':'1','is_st':'0','volume':100000000.,'limit_up':11.,'limit_down':9.,
            'score_eligible':True} for date in (prior,day)]
        relative = 'daily/'+symbol+'.parquet'
        path = root/relative
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_parquet(path,index=False)
        files[relative] = {'sha256':paper.file_hash(path)}
        daily_files[symbol] = relative
        last_rows[code] = rows[-1]
    manifest = {'sessions':[prior,day],'files':files,'daily_files':daily_files}
    paper.once(root/'manifest.json',manifest)
    return {'root':str(root),'manifest_pin':paper.file_hash(root/'manifest.json'),
        'history_sessions':[prior,day],'observed_at':day+'T16:30:00+08:00','last_rows':last_rows}


def check_real_daily_market_projection_uses_source_flags_and_prices(tmp_path,monkeypatch):
    monkeypatch.setattr(paper,'datetime',Clock)
    Clock.current = datetime(2026,11,17,10,tzinfo=UTC)
    bundle = make_bundle(tmp_path/'bundle','2026-11-17',['sh.600000'])
    session,evidence = paper.market_from_bundle(bundle,'2026-11-17',
        ['2026-11-13','2026-11-16','2026-11-17','2026-11-18'],['sh.600000'])
    security = session.securities['SH600000']
    assert security.raw_open == security.raw_close == D(10)
    assert security.corporate_action_clear is True and security.block_reason() is None
    assert evidence['SH600000']['corporate_action_complete_census'] is False


def check_late_projection_requires_the_session_mark_only_target(tmp_path,monkeypatch):
    monkeypatch.setattr(paper,'datetime',Clock)
    Clock.current = datetime(2026,11,18,10,tzinfo=UTC)
    day = '2026-11-17'
    bundle = make_bundle(tmp_path/'bundle',day,['sh.600000'])
    bundle['observed_at'] = '2026-11-18T16:30:00+08:00'
    calendar = ['2026-11-13','2026-11-16',day,'2026-11-18']
    target = paper.ForwardMarkOnlyTarget(
        'fixture','signal','source','model',paper.session_time('2026-11-16',18),
        paper.session_time(day,9,30),{},('test',),
    )
    with unittest.TestCase().assertRaisesRegex(ValueError,'SAME_DAY_OBSERVATIONS_REQUIRED'):
        paper.market_from_bundle(bundle,day,calendar,['sh.600000'])
    with unittest.TestCase().assertRaisesRegex(ValueError,'SAME_DAY_OBSERVATIONS_REQUIRED'):
        paper.market_from_bundle(bundle,day,calendar,['sh.600000'],late_mark_target=object())
    row,_ = paper.market_from_bundle(bundle,day,calendar,['sh.600000'],late_mark_target=target)
    assert row.trading_day.isoformat() == day and row.observed_at.isoformat() == bundle['observed_at']


def check_target_packet_round_trip_and_five_session_cadence(tmp_path,monkeypatch):
    monkeypatch.setattr(paper,'datetime',Clock)
    Clock.current = datetime(2026,11,16,12,tzinfo=UTC)
    account = object.__new__(paper.DailyTop20Paper)
    account.root = tmp_path
    sessions = ['2026-11-17','2026-11-18','2026-11-19','2026-11-20','2026-11-23','2026-11-24']
    account.config = {'calendar':['2026-11-16',*sessions],'sessions':sessions,
        'account_id':'fixture-top20','model':{'source_revision':'fixture'}}
    account.runtime = {'fixture':'native'}
    frozen = []
    account.book = type('Book',(),{'freeze':lambda _,target:frozen.append(target)})()
    snapshots = []
    monkeypatch.setattr(account,'snapshot',lambda name:snapshots.append(name))
    calls = []
    def scores(*args):
        calls.append(True)
        return (('SH600000',D('1')),)
    monkeypatch.setattr(paper,'score_bundle',scores)
    for signal in ['2026-11-16','2026-11-17','2026-11-23']:
        account.freeze_next({'history_sessions':[signal],'manifest_pin':'source'})
    assert [target.action for target in frozen] == ['TOPK_DROPOUT','MARK_ONLY','TOPK_DROPOUT']
    assert len(calls) == 2
    account.freeze_next({'history_sessions':['2026-11-16'],'manifest_pin':'source'})
    assert len(calls) == 2
    assert frozen[-1].identity == frozen[0].identity
    assert snapshots[-1] == 'target-2026-11-17'
    assert paper.parse_target(paper.read(account.target_path(sessions[0]))).identity == frozen[0].identity


def check_native_top20_pipeline_and_local_ledger_archive(tmp_path,monkeypatch):
    if importlib.util.find_spec('qlib') is None:
        raise unittest.SkipTest('Native Qlib unavailable locally')
    from qtrade.research import forward_paper
    monkeypatch.setattr(paper,'datetime',Clock)
    monkeypatch.setattr(forward_paper,'datetime',Clock)
    Clock.current = datetime(2026,11,16,12,tzinfo=UTC)
    root = tmp_path/'account'
    root.mkdir()
    codes = ['sz.'+str(number).zfill(6) for number in range(1,31)]
    config = {'account_id':'synthetic-top20','profile_id':'fixture','opening_cash':'1000000',
        'runtime_root':str(tmp_path/'local-runtime'),'shared_daily_root':str(tmp_path/'feed'),
        'sessions':['2026-11-17','2026-11-18'],
        'calendar':['2026-11-13','2026-11-16','2026-11-17','2026-11-18','2026-11-19'],
        'universe':codes,'model':{'source_revision':'synthetic'},
        'live_trading_enabled':False,'broker_orders_enabled':False,
        'policy':{'topk':20,'n_drop':2,'hold_thresh':5,'risk_degree':'0.8'}}
    paper.once(root/'config.json',config)
    first = make_bundle(tmp_path/'source16','2026-11-16',codes)
    current = [first]
    monkeypatch.setattr(paper,'latest_bundle',lambda _:current[0])
    monkeypatch.setattr(paper,'score_bundle',lambda *args:tuple(
        (code.replace('.','').upper(),D(100-index)) for index,code in enumerate(codes)))
    account = paper.DailyTop20Paper(root,actor='synthetic test operator')
    assert account.tick()['target_frozen'] is True
    with paper.sqlite3.connect(root/'ledger-snapshots/target-2026-11-17/forward.sqlite') as archive:
        assert archive.execute('SELECT count(*) FROM targets').fetchone()[0] == 1
    assert account.publish_status()['completed_sessions'] == 0
    second = make_bundle(tmp_path/'source17','2026-11-17',codes)
    current[0] = second
    Clock.current = datetime(2026,11,17,10,tzinfo=UTC)
    result = account.tick()
    assert result['completed_sessions'] == 1 and result['simulated_fills'] == 20
    assert len(result['holdings']) == 20 and result['fees_cny'] > 0
    assert result['nav_cny'] == 1000000-result['fees_cny']
    assert account.tick()['simulated_fills'] == 20
    assert (root/'ledger-snapshots/2026-11-17/operations.sqlite').is_file()
    assert paper.read(root/'targets/2026-11-18.json')['action'] == 'MARK_ONLY'
    if importlib.util.find_spec('fcntl') is None:
        return
    from scripts import reconcile_top20_late_mark as recovery
    day = '2026-11-18'
    snapshot = tmp_path/'feed'/'snapshots'/day/'test-bundle'
    snapshot.parent.mkdir(parents=True)
    late = make_bundle(snapshot,day,codes)
    late['observed_at'] = '2026-11-19T16:30:00+08:00'
    current[0] = late
    Clock.current = datetime(2026,11,19,10,tzinfo=UTC)
    with unittest.TestCase().assertRaisesRegex(ValueError,'SAME_DAY_OBSERVATIONS_REQUIRED'):
        account.tick()
    account.book.bundle.report_incident('Top20 PAPER requires reconciliation')
    manifest_path = snapshot/'manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = paper.read(manifest_path)
    active_symbol = next(iter(result['holdings']))
    relative = manifest['daily_files'][active_symbol]
    shard = snapshot/relative
    original_shard = shard.read_bytes()
    frame = pd.read_parquet(shard)
    frame.loc[frame['date'].eq('2026-11-17'),['close','hfq_close']] = [11.,22.]
    frame.loc[frame['date'].eq(day),'preclose'] = 11.
    frame.to_parquet(shard,index=False)
    manifest['files'][relative]['sha256'] = paper.file_hash(shard)
    paper.publish(manifest_path,manifest)
    late['manifest_pin'] = paper.file_hash(manifest_path)
    with unittest.TestCase().assertRaisesRegex(ValueError,'PRIOR_QUOTE_CHANGED'):
        recovery.review(root,day)
    shard.write_bytes(original_shard)
    manifest_path.write_bytes(manifest_bytes)
    late['manifest_pin'] = paper.file_hash(manifest_path)
    plan,_,_,_,_ = recovery.review(root,day)
    lock = tmp_path/'paper-writer.lock'
    lock.touch()
    import fcntl
    with lock.open('r+b') as holder:
        fcntl.flock(holder,fcntl.LOCK_EX)
        with unittest.TestCase().assertRaises(BlockingIOError):
            recovery.apply(root,day,lock,lock.stat().st_ino,'test late mark',paper.digest(plan))
    assert not (root/'sessions'/(day+'.json')).exists()
    receipt = recovery.apply(root,day,lock,lock.stat().st_ino,'test late mark',paper.digest(plan))
    close = paper.read(root/'sessions'/(day+'.json'))
    assert receipt['state'] == 'LATE_MARK_ONLY_RECONCILED'
    assert D(receipt['net_pnl_cny']) == 0
    assert close['holdings'] == result['holdings'] and not close['orders'] and not close['fills']
    assert datetime.fromisoformat(close['observed_at']) == datetime.fromisoformat(late['observed_at'])
    assert day in paper.read(root/'state.json')['completed_sessions']


class Replacements:
    def __init__(self,stack):
        self.stack = stack

    def setattr(self,owner,name,value):
        return self.stack.enter_context(patch.object(owner,name,value))


class Top20PaperTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.replacements = Replacements(stack)

    def test_price_basis(self):
        check_observed_price_basis_continuity_and_unknown_marks()

    def test_feature_history_lineage(self):
        check_feature_history_uses_frozen_overlap_and_actual_future()

    def test_market_projection(self):
        check_real_daily_market_projection_uses_source_flags_and_prices(self.root,self.replacements)

    def test_late_mark_projection(self):
        check_late_projection_requires_the_session_mark_only_target(self.root,self.replacements)

    def test_prospective_targets(self):
        check_target_packet_round_trip_and_five_session_cadence(self.root,self.replacements)

    def test_native_pipeline(self):
        check_native_top20_pipeline_and_local_ledger_archive(self.root,self.replacements)


if __name__ == '__main__':
    unittest.main()
