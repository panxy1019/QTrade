"""A new prospective Top20 account over the existing PAPER and native model APIs."""
from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, date, datetime, time
from decimal import Decimal as D
import json
import math
from pathlib import Path
import sqlite3
from uuid import uuid4
from zoneinfo import ZoneInfo

from qtrade.domain import RuntimeMode
from qtrade.execution import FeeSchedule
from qtrade.research.forward_paper import (
    ForwardMarkOnlyTarget, ForwardPaperBook, ForwardTopkTarget, ObservedSecurity, ObservedSession,
)
from qtrade.research.qlib_core import features, forward, runner
from qtrade.research.topk_forward import TopkPolicy, native_runtime
from qtrade.research.workflow import digest
from qtrade.research.data_versions import file_hash

ZONE = ZoneInfo('Asia/Shanghai')
LIMITATIONS = (
    'DAILY_OPEN_PRICE_SIMULATION_SETTLED_AFTER_REAL_CLOSE',
    'MAIN_BOARD_UNIVERSE_FROM_EXPLICIT_SHARED_DAILY_SOURCE',
    'HISTORICAL_PIT_UNCERTIFIED_MODEL_NOT_PROFIT_CERTIFIED',
    'CASH_AND_SHARE_ACTIONS_REQUIRE_RECONCILIATION_ON_OBSERVED_PRICE_BASIS_CHANGE',
    'PAPER_CENT_ROUNDING_AND_WHOLE_LOTS_DIFFER_FROM_RESEARCH_BACKTEST',
)


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False)+'\n',
                         encoding='utf-8')
    temporary.replace(path)


def once(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != json.loads(json.dumps(value, default=str)):
            raise ValueError('TOP20_ARCHIVE_CONFLICT')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=str, allow_nan=False)


def session_time(day, hour, minute=0):
    return datetime.combine(date.fromisoformat(day), time(hour,minute), ZONE)


def mainboard(code):
    return code.startswith(('sh.600','sh.601','sh.603','sh.605','sz.000','sz.001','sz.002','sz.003'))


def model_feature_history(model):
    task = read(Path(model['root'])/'task.json')
    root = Path(task['dataset']['kwargs']['dataset_root'])
    contract = read(root/'contract.json')
    pin = file_hash(root/'contract.json')
    if pin != model['identity']['dataset_contract_sha256']:
        raise ValueError('TOP20_MODEL_FEATURE_HISTORY_BINDING')
    return {'root':str(root),'contract_sha256':pin,'end':contract['end'],
            'tail_sessions':61,'anchor':'FIRST_POSITIVE_HISTORICAL_HFQ_CLOSE'}


def create(root, request, actor):
    root = Path(root)
    if root.exists() or not actor.strip() or D(request['opening_cash']) != D('1000000'):
        raise ValueError('TOP20_NEW_EXPLICIT_ACCOUNT_REQUIRED')
    base = Path(request['base_source_root'])
    contract, master = read(base/'contract.json'), read(base/'master.json')
    records = {row['code']:row for row in master['rows']}
    universe = sorted(code for code in contract['instruments']
                      if mainboard(code) and records[code].get('type') == '1')
    calendar = request['calendar']
    sessions = [day for day in calendar if day >= request['first_session']][:20]
    if len(universe) < 20 or len(sessions) != 20 or session_time(sessions[0],9,30) <= datetime.now(UTC):
        raise ValueError('TOP20_FUTURE_WINDOW_REQUIRED')
    model = forward._native_reference(Path(request['model_run_root']))
    body = {**request,'schema_version':'qtrade.top20-paper-profile.v1','actor':actor,
        'created_at':datetime.now(UTC).isoformat(),'universe':universe,'sessions':sessions,
        'base_contract_sha256':file_hash(base/'contract.json'),'model':model,
        'feature_history':model_feature_history(model),
        'policy':{'topk':20,'n_drop':2,'hold_thresh':5,'risk_degree':'0.8'},
        'fees':{'buy_commission':'0.0008','sell_tax':'0.0005','minimum_commission':'5'},
        'limitations':list(LIMITATIONS),'live_trading_enabled':False,'broker_orders_enabled':False}
    config = {**body,'profile_id':digest(body)}
    root.mkdir(parents=True)
    once(root/'config.json',config)
    publish(root/'status.json',{'schema_version':'qtrade.top20-paper-status.v1',
        'account_id':config['account_id'],'profile_id':config['profile_id'],
        'state':'CREATED_WAITING_EXPLICIT_START','cash_cny':1000000,'nav_cny':1000000,
        'net_profit_cny':0,'net_return':0,'max_drawdown':0,'completed_sessions':0,
        'simulated_fills':0,'first_session':sessions[0],'last_session':None,'holdings':{},
        'fees_cny':0,'live_trading_enabled':False,'broker_orders_enabled':False})
    return config


def parse_target(value):
    body = dict(value)
    for key in ('generated_at','execution_at'):
        body[key] = datetime.fromisoformat(body[key])
    body['limitations'] = tuple(body['limitations'])
    body['weights'] = {key:D(item) for key,item in body['weights'].items()}
    if body['action'] == 'MARK_ONLY':
        return ForwardMarkOnlyTarget(**body)
    body['scores'] = tuple((symbol,D(score)) for symbol,score in body['scores'])
    body['score_session'] = date.fromisoformat(body['score_session'])
    body['policy'] = TopkPolicy(**{**body['policy'],'risk_degree':D(body['policy']['risk_degree'])})
    return ForwardTopkTarget(**body)


def observed_action_continuity(previous, current):
    """Require unchanged raw reference and overlapping rounded-HFQ factor intervals."""
    if not previous.get('raw_valid') or not current.get('raw_valid'):
        return None
    if any(row.get(field) is None for row,field in (
        (previous,'close'),(previous,'hfq_close'),(current,'close'),
        (current,'hfq_close'),(current,'preclose'))):
        return None
    prior_close, reference = D(str(previous['close'])), D(str(current['preclose']))
    if not prior_close.is_finite() or not reference.is_finite():
        return None
    if abs(prior_close-reference) > D('0.000001'):
        return False
    intervals = []
    for row in (previous,current):
        close, adjusted = D(str(row['close'])), D(str(row['hfq_close']))
        if not close.is_finite() or not adjusted.is_finite() or close <= 0 or adjusted <= 0:
            return None
        half_unit = D('0.0005')
        intervals.append(((adjusted-half_unit)/close,(adjusted+half_unit)/close))
    return max(item[0] for item in intervals) <= min(item[1] for item in intervals)


def market_from_bundle(bundle, day, calendar, universe, *, late_mark_target=None):
    import pandas as pd
    root = Path(bundle['root'])
    manifest = read(root/'manifest.json')
    if file_hash(root/'manifest.json') != bundle['manifest_pin'] or manifest['sessions'][-1] != day:
        raise ValueError('TOP20_MARKET_BUNDLE_BINDING')
    observed = datetime.fromisoformat(bundle['observed_at'])
    if observed.astimezone(ZONE).date().isoformat() != day:
        if (not isinstance(late_mark_target, ForwardMarkOnlyTarget)
                or late_mark_target.execution_at != session_time(day,9,30)):
            raise ValueError('TOP20_SAME_DAY_OBSERVATIONS_REQUIRED')
        late_mark_target.validate()
    offset = calendar.index(day)
    previous, following = calendar[offset-1], calendar[offset+1]
    securities, provenance = {}, {}
    for code in universe:
        symbol = code.replace('.','').upper()
        name = manifest['daily_files'].get(symbol)
        if name is None:
            continue
        path = root/name
        if file_hash(path) != manifest['files'][name]['sha256']:
            raise ValueError('TOP20_MARKET_SHARD_CHANGED')
        rows = pd.read_parquet(path).to_dict('records')
        by_day = {row['date']:row for row in rows}
        current, prior = by_day.get(day), by_day.get(previous)
        if current is None or prior is None:
            continue
        suspended = current.get('tradestatus') == '0'
        known_status = current.get('tradestatus') in ('0','1') and current.get('is_st') in ('0','1')
        if not known_status:
            continue
        action_clear = observed_action_continuity(prior,current)
        carried = False
        if suspended and not current.get('raw_valid') and prior.get('raw_valid'):
            opening = closing = D(str(prior['close']))
            upper = D(str(current['limit_up'])) if current.get('limit_up') else None
            lower = D(str(current['limit_down'])) if current.get('limit_down') else None
            action_clear, carried = True, True
        else:
            if not current.get('raw_valid'):
                continue
            opening, closing = D(str(current['open'])),D(str(current['close']))
            upper = D(str(current['limit_up'])) if current.get('limit_up') else None
            lower = D(str(current['limit_down'])) if current.get('limit_down') else None
        evidence = {'manifest_sha256':bundle['manifest_pin'],'file':name,
            'corporate_action_basis':'OBSERVED_PRECLOSE_AND_HFQ_FACTOR_CONTINUITY',
            'corporate_action_complete_census':False,'confirmed_suspension_last_mark':carried}
        volume = current.get('volume')
        quantity = int(volume) if volume is not None and math.isfinite(float(volume)) else 0
        securities[symbol] = ObservedSecurity(symbol,'SSE' if code.startswith('sh') else 'SZSE',
            opening,closing,quantity,100,D('0.01'),suspended,
            current['is_st']=='1',upper,lower,action_clear,digest(evidence),
            int(prior['volume']) if prior.get('raw_valid') else None)
        provenance[symbol] = evidence
    session = ObservedSession(date.fromisoformat(day),date.fromisoformat(previous),
        date.fromisoformat(following),session_time(day,9,30),session_time(day,15),observed,
        digest(calendar),bundle['manifest_pin'],securities)
    session.validate(datetime.now(UTC))
    return session,provenance


def aligned_feature_history(training, observed, cutoff, asof):
    import pandas as pd
    historical = training.loc[training['date'] <= cutoff]
    valid = historical['adjustment_valid'].fillna(False) & historical['hfq_close'].gt(0) & historical['close'].gt(0)
    future = observed.loc[(observed['date'] > cutoff) & (observed['date'] <= asof)]
    return pd.concat([historical.loc[valid].head(1),historical.tail(61),future]).drop_duplicates(
        'date',keep='last').sort_values('date').reset_index(drop=True)


def aligned_feature_provider(config, bundle, symbols, output, manifest):
    import pandas as pd
    from qtrade.research.combinatorial_data import (
        _write_provider_calendars, _write_provider_symbol, normalize_quotes,
    )
    binding = config.get('feature_history') or model_feature_history(config['model'])
    historical = Path(binding['root'])
    if file_hash(historical/'contract.json') != binding['contract_sha256']:
        raise ValueError('TOP20_FROZEN_FEATURE_HISTORY_CHANGED')
    original_manifest = read(historical/'manifest.json')
    day = bundle['history_sessions'][-1]
    calendar = read(historical/'contract.json')['sessions'] + [
        value for value in bundle['history_sessions'] if binding['end'] < value <= day]
    provider = Path(output)/'feature-providers'/uuid4().hex
    future = [value for value in config['calendar'] if value > day][:3]
    _write_provider_calendars(provider,calendar,future)
    (provider/'instruments').mkdir()
    (provider/'instruments/all.txt').write_text(''.join(
        f'{symbol}\t{calendar[0]}\t{day}\n' for symbol in symbols),encoding='ascii')
    inputs = {}
    for symbol in symbols:
        code = symbol[:2].lower()+'.'+symbol[2:]
        name = 'daily/'+code+'.parquet'
        path = historical/name
        history_pin = file_hash(path)
        if history_pin != original_manifest['files'][name]['sha256']:
            raise ValueError('TOP20_TRAINING_HISTORY_SHARD_CHANGED')
        future_name = manifest['daily_files'][symbol]
        future_path = Path(bundle['root'])/future_name
        future_pin = file_hash(future_path)
        if future_pin != manifest['files'][future_name]['sha256']:
            raise ValueError('TOP20_FORWARD_FEATURE_SHARD_CHANGED')
        rows = aligned_feature_history(pd.read_parquet(path),pd.read_parquet(future_path),binding['end'],day)
        _write_provider_symbol(provider,symbol,normalize_quotes(rows,calendar))
        inputs[symbol] = {'historical_sha256':history_pin,'forward_file':future_name,'forward_sha256':future_pin}
    metadata = {'feature_history':binding,'forward_manifest_sha256':bundle['manifest_pin'],
        'forward_root':bundle['root'],'score_session':day,'provider':str(provider),'inputs':inputs}
    once(provider/'feature-source.json',metadata)
    publish(Path(output)/'feature-source.json',metadata)
    return provider


def score_bundle(config, bundle, output):
    import numpy as np
    import pandas as pd
    day = bundle['history_sessions'][-1]
    manifest = read(Path(bundle['root'])/'manifest.json')
    if file_hash(Path(bundle['root'])/'manifest.json') != bundle['manifest_pin']:
        raise ValueError('TOP20_FEATURE_SOURCE_CHANGED')
    rows = bundle['last_rows']
    symbols = sorted(code.replace('.','').upper() for code in config['universe']
                     if rows.get(code,{}).get('score_eligible') is True)
    index = pd.MultiIndex.from_product([pd.to_datetime([day]),symbols],names=['datetime','instrument'])
    if not symbols:
        return ()
    Path(output).mkdir(parents=True,exist_ok=True)
    provider = aligned_feature_provider(config,bundle,symbols,output,manifest)
    runner._initialize(provider,Path(output)/'tracking')
    frame = features.evaluate(provider,symbols,index,features.descriptor('native9'))
    frame = frame.loc[:,config['model']['identity']['factor_ids']]
    scores = forward._restore_scores(config,frame)
    if not scores.index.equals(index) or not np.isfinite(scores.to_numpy()).all():
        raise ValueError('TOP20_FINITE_SOURCE_SCORE_GRID')
    Path(output).mkdir(parents=True,exist_ok=True)
    frame.to_parquet(Path(output)/'features.parquet')
    scores.rename('score').to_frame().to_parquet(Path(output)/'scores.parquet')
    return tuple((symbol,D(str(value))) for (_,symbol),value in scores.items())


def latest_bundle(feed):
    feed = Path(feed)
    state_path = feed/'state.json'
    if not state_path.exists():
        return None
    state = read(state_path)
    if state.get('pending_bundle'):
        path = Path(state['pending_bundle'])
    elif state.get('history_files'):
        path = Path(next(iter(state['history_files'].values()))).parent.parent/'bundle.json'
    else:
        return None
    return read(path) if path.is_file() else None


def benchmark_bar(bundle, day):
    path = Path(bundle['root'])/'benchmark-observation.json'
    if not path.exists():
        return None
    document = read(path)
    observation = document.get('observations',{}).get('hfq',{})
    selected = [row for row in observation.get('rows',[]) if row.get('date') == day]
    if len(selected) != 1:
        return None
    try:
        values = {name:float(selected[0][name]) for name in ('open','close')}
    except (KeyError,TypeError,ValueError):
        return None
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        return None
    return {**values,'source_sha256':file_hash(path),'observed_at':observation.get('observed_at')}


class DailyTop20Paper:
    def __init__(self, root, *, actor):
        self.root = Path(root)
        self.config = read(self.root/'config.json')
        self.state = read(self.root/'state.json') if (self.root/'state.json').exists() else {
            'completed_sessions':[],'created_at':datetime.now(UTC).isoformat()}
        if not actor.strip():
            raise ValueError('TOP20_EXPLICIT_START_OR_RECONCILIATION_ACTOR')
        local = Path(self.config['runtime_root'])
        local.mkdir(parents=True,exist_ok=True)
        self.book = ForwardPaperBook(local,strategy_id=self.config['account_id'],mode=RuntimeMode.PAPER,
            opening_cash=D(self.config['opening_cash']),
            fees=FeeSchedule('top20-8bp-5bp-min5-v1',D('0.0008'),D('0.0005'),D('5')))
        self.book.recover(actor=actor)
        self.runtime = native_runtime()
        self.phase = 'WAITING_FIRST_SIGNAL'
        self.snapshot('initial')
        self.publish_status()

    def target_path(self, day):
        return self.root/'targets'/(day+'.json')

    def snapshot(self, name):
        destination = self.root/'ledger-snapshots'/name
        destination.mkdir(parents=True,exist_ok=True)
        for filename in ('forward.sqlite','operations.sqlite'):
            target = destination/filename
            if target.exists():
                continue
            temporary = target.with_name(filename+'.'+uuid4().hex+'.tmp')
            source = self.book.db if filename == 'forward.sqlite' else sqlite3.connect(
                Path(self.config['runtime_root'])/filename)
            with sqlite3.connect(temporary) as output:
                source.backup(output)
            if filename != 'forward.sqlite':
                source.close()
            temporary.replace(target)

    def freeze_next(self, bundle):
        signal = bundle['history_sessions'][-1]
        calendar = self.config['calendar']
        day = calendar[calendar.index(signal)+1]
        if day not in self.config['sessions']:
            return
        if self.target_path(day).exists():
            self.book.freeze(parse_target(read(self.target_path(day))))
            self.snapshot('target-'+day)
            return
        now = datetime.now(UTC)
        execution = session_time(day,9,30)
        if now >= execution:
            raise ValueError('TOP20_PROSPECTIVE_TARGET_DEADLINE_MISSED')
        index = self.config['sessions'].index(day)
        common = (self.config['account_id'],digest({'bundle':bundle['manifest_pin'],'day':day}),
            bundle['manifest_pin'],self.config['model']['source_revision'],now,execution,{},LIMITATIONS)
        if index % 5 == 0:
            output = self.root/'signals'/day
            scores = score_bundle(self.config,bundle,output)
            target = ForwardTopkTarget(*common,scores,date.fromisoformat(signal),
                TopkPolicy(20,2,5,D('0.8')),self.runtime) if scores else ForwardMarkOnlyTarget(*common)
        else:
            target = ForwardMarkOnlyTarget(*common)
        packet = json.loads(json.dumps(asdict(target),default=str))
        once(self.target_path(day),packet)
        self.book.freeze(target)
        self.snapshot('target-'+day)

    def record_observed_close(self, day, bundle, target, market, evidence):
        result = self.book.observe(target,market)
        once(self.root/'sessions'/(day+'.json'),json.loads(json.dumps(result,default=str)))
        once(self.root/'sessions'/(day+'-source.json'),evidence)
        once(self.root/'sessions'/(day+'-benchmark.json'),benchmark_bar(bundle,day))
        if result['net_asset_value'] is None:
            raise ValueError('TOP20_ACCOUNT_VALUATION_RECONCILIATION_REQUIRED')
        self.snapshot(day)
        self.state['completed_sessions'].append(day)
        publish(self.root/'state.json',self.state)
        return result

    def tick(self):
        bundle = latest_bundle(self.config['shared_daily_root'])
        if bundle is None:
            self.phase = 'WAITING_FIRST_SIGNAL'
            return self.publish_status()
        day = bundle['history_sessions'][-1]
        pending = [day for day in self.config['sessions'] if day not in self.state['completed_sessions']]
        if not pending:
            self.phase = 'PAPER_WINDOW_COMPLETE'
            return self.publish_status()
        first = pending[0]
        if day >= first and datetime.now(UTC) >= session_time(first,15):
            if day != first or not self.target_path(first).exists():
                raise ValueError('TOP20_MISSING_PROSPECTIVE_SESSION_RECONCILIATION_REQUIRED')
            target = parse_target(read(self.target_path(first)))
            market,evidence = market_from_bundle(bundle,first,self.config['calendar'],self.config['universe'])
            self.record_observed_close(first,bundle,target,market,evidence)
        self.freeze_next(bundle)
        self.phase = 'WAITING_REAL_CLOSE' if self.target_path(pending[0]).exists() else 'WAITING_NEXT_SIGNAL'
        return self.publish_status()

    def publish_status(self, error=None):
        rows = [read(self.root/'sessions'/(day+'.json')) for day in self.state['completed_sessions']]
        initial = D(self.config['opening_cash'])
        navs = [initial,*[D(str(row['net_asset_value'])) for row in rows]]
        peak,drawdown = initial,D(0)
        for nav in navs:
            peak = max(peak,nav)
            drawdown = min(drawdown,nav/peak-1)
        fills = [trade for row in rows for trade in row['fills']]
        fees = sum((D(str(trade['fee'])) for trade in fills),D(0))
        account = self.book.bundle.ledger.account
        next_day = next((day for day in self.config['sessions'] if day not in self.state['completed_sessions']),None)
        benchmark = [read(self.root/'sessions'/(day+'-benchmark.json')) for day in self.state['completed_sessions']]
        reference = (D('0.8')*(D(str(benchmark[-1]['close']))/D(str(benchmark[0]['open']))-1)
                     if benchmark and benchmark[0] and benchmark[-1] else None)
        net_return = navs[-1]/initial-1
        gross_pnl = navs[-1]-initial+fees
        review = '累计5个真实会话后比较价格贡献、费用和ETF参考收益。'
        if len(rows) >= 5:
            if gross_pnl < 0:
                review = '股票价格贡献为负，下一版优先检查信号、持仓和市场环境。'
            elif net_return < 0:
                review = '价格贡献为正而净收益为负，下一版优先比较更低换手的费用影响。'
            elif reference is not None and net_return < reference:
                review = '净收益低于ETF价格参考，下一版比较选股、仓位和现金贡献。'
            else:
                review = '继续固定参数观察下一个5会话区间，再比较收益、费用和回撤。'
        feed_path = Path(self.config['shared_daily_root'])/'status.json'
        feed_status = read(feed_path) if feed_path.exists() else {}
        train = self.config['model'].get('identity',{}).get('segments',{}).get('train',[None,None])
        status = {'schema_version':'qtrade.top20-paper-status.v1','account_id':self.config['account_id'],
            'profile_id':self.config['profile_id'],'state':self.phase,'observed_at':datetime.now(UTC).isoformat(),
            'cash_cny':float(account.cash),'nav_cny':float(navs[-1]),'net_profit_cny':float(navs[-1]-initial),
            'net_return':float(navs[-1]/initial-1),'max_drawdown':float(drawdown),
            'fees_cny':float(fees),'gross_price_pnl_cny':float(navs[-1]-initial+fees),
            'completed_sessions':len(rows),'simulated_fills':len(fills),'first_session':self.config['sessions'][0],
            'last_session':self.state['completed_sessions'][-1] if rows else None,'next_session':next_day,
            'target_frozen':bool(next_day and self.target_path(next_day).exists()),
            'holdings':{s:position.quantity for s,position in account.positions.items() if position.quantity},
            'policy':self.config['policy'],'universe_count':len(self.config['universe']),
            'mode':'DAILY_DELAYED_SETTLEMENT_SIMULATION','live_trading_enabled':False,
            'broker_orders_enabled':False,'online_auto_retraining':False,
            'historical_pit_certified':False,'limitations':list(LIMITATIONS),'error':error,
            'etf_price_reference_return':float(reference) if reference is not None else None,
            'etf_reference_basis':'80_PERCENT_INITIAL_HFQ_OPEN_TO_CLOSE_PRICE_RETURN_BEFORE_COSTS',
            'excess_to_etf_price_reference':float(net_return-reference) if reference is not None else None,
            'review':review,
            'source_data_session':feed_status.get('last_source_session'),
            'source_phase':feed_status.get('state'),'source_observed_at':feed_status.get('observed_at'),
            'source_next_collection_at':feed_status.get('next_collection_at'),
            'model_train_end':train[1],
            'equity':[{'session':day,'nav_cny':float(nav)} for day,nav in
                zip(self.state['completed_sessions'],navs[1:],strict=True)],
            'review_due':len(rows)>0 and len(rows)%5==0}
        if error is not None:
            status['nav_cny'] = status['net_profit_cny'] = status['net_return'] = None
            status['excess_to_etf_price_reference'] = None
        publish(self.root/'status.json',status)
        return status
