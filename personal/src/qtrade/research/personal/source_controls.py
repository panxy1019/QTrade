"""Read original mainboard controls alongside RAW execution, before account changes.

Reuse the fixed-source readiness reader and the personal native engine. A RAW
factor1 is only a share unit. It never erases the original factor, lifecycle or
missing-mark requirements. These checks admit a conditional historical path,
not complete corporate-action coverage, historical PIT, an account or a broker.
"""
from __future__ import annotations

from bisect import bisect_left
from copy import deepcopy
from decimal import Decimal,ROUND_HALF_UP
from pathlib import Path
from typing import Any

from qtrade.research import dynamic_pool
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path,read_json
from .contract import digest,mainboard_code
from .data_audit import _valid_basis
from .fees import require


class SourceControlRejected(ValueError):
    def __init__(self,context: dict[str,Any]):
        self.context=context
        super().__init__('PERSONAL_'+context['reason'])


def raw_quote_shard(rows: list[dict[str,Any]],calendar: list[str]) -> Any:
    """Same daily capacity/limit proxies, RAW quantities and float32 provider bytes."""
    import numpy as np
    import pandas as pd
    require([r['date'] for r in rows]==calendar,'SOURCE_CONTROL_CALENDAR')
    available=np.array([r.get('raw_valid') is True and r.get('candidate') is True and
        r.get('list_state')=='LISTED' and r.get('tradestatus')=='1' and dynamic_pool.valid_bar(r) for r in rows])
    values={'$'+field:np.array([r.get(field) for r in rows],dtype='float64')
            for field in ['open','high','low','close','volume','amount']}
    values['$factor']=np.ones(len(rows))
    with np.errstate(invalid='ignore',divide='ignore'):
        values['$vwap']=values['$amount']/values['$volume']
    previous_volume=np.r_[np.nan,values['$volume'][:-1]]
    capacity=np.where(available & np.r_[False,available[:-1]],previous_volume*.01,0.0)
    for field in list(values):values[field]=np.where(available,values[field],np.nan)
    for direction in ['buy','sell']:
        allowed=np.array([r.get(direction+'_eligible') is True for r in rows])
        values['$'+direction+'_block']=(~(available & allowed)).astype(float)
    values['$capacity']=capacity
    preclose=np.array([r.get('preclose') for r in rows],dtype='float64')
    with np.errstate(invalid='ignore',divide='ignore'):
        values['$change']=np.where(available & (preclose>0),values['$close']/preclose-1,np.nan)
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        quotes=pd.DataFrame(values,index=pd.DatetimeIndex(calendar,name='datetime')).astype('float32').astype('float64')
    numeric=quotes[['$open','$high','$low','$close','$volume','$amount','$factor','$vwap']].to_numpy()
    require(np.all(~available | (np.isfinite(numeric).all(axis=1) & (numeric>0).all(axis=1))),
            'SOURCE_CONTROL_PROVIDER_RANGE')
    require(np.isfinite(quotes['$capacity']).all() and (quotes['$capacity']>=0).all(),
            'SOURCE_CONTROL_PROVIDER_CAPACITY')
    return quotes


class FixedSourceControls:
    def __init__(self,proposal: dict[str,Any],scope: Any):
        from .economic_readiness import audit_readiness
        self.proposal=deepcopy(proposal)
        self.root=scope.input_path(Path(proposal['data_root']))
        for field in ['coverage_audit','h5_audit']:scope.input_path(Path(proposal[field]['path']))
        self.readiness=audit_readiness(self.proposal)
        self.pins=deepcopy(self.readiness['source_verification']['file_pins'])
        contract=read_json(self.root/'contract.json')
        self.parent_instruments=list(contract['instruments'])
        self.calendar=list(contract['sessions'])
        self.offsets={day:i for i,day in enumerate(self.calendar)}
        self.master={r['code'].replace('.','').upper():r for r in read_json(self.root/'master.json')['rows']}
        self.instruments=sorted(c.replace('.','').upper() for c in contract['instruments'] if
            mainboard_code(c.replace('.','').upper()) and self.master[c.replace('.','').upper()].get('type')=='1')
        require(len(self.instruments)==len([n for n in self.pins if n.startswith('daily/')]),
                'SOURCE_CONTROL_COMPLETE_PARENT')
        self.identity=digest(self.descriptor())

    def descriptor(self) -> dict[str,Any]:
        return {'proposal':self.proposal,'readiness_id':self.readiness['readiness_id'],
                'source_file_pins':self.pins,'calendar':self.calendar,'instruments':self.instruments,
                'parent_instruments':self.parent_instruments,'master':self.master}

    def verify_unchanged(self) -> None:
        require(self.identity==digest(self.descriptor()) and self.offsets=={day:i for i,day in enumerate(self.calendar)} and
                self.readiness['readiness_id']==digest({k:v for k,v in self.readiness.items() if k!='readiness_id'}),
                'SOURCE_CONTROL_READER_CHANGED')
        for name,pin in self.pins.items():
            p=plain_path(self.root/name)
            require(p.is_relative_to(self.root) and ('bytes' not in pin or p.stat().st_size==pin['bytes']) and
                    file_hash(p)==pin['sha256'],'SOURCE_CONTROL_ORIGINAL_BYTES')
        for field in ['coverage_audit','h5_audit']:
            reference=self.proposal[field]
            require(file_hash(plain_path(Path(reference['path'])))==reference['sha256'],'SOURCE_CONTROL_AUDIT_BYTES')

    def read_symbol(self,code: str) -> list[dict[str,Any]]:
        import pyarrow.parquet as pq
        require(code in self.instruments,'SOURCE_CONTROL_INSTRUMENT')
        vendor=code[:2].lower()+'.'+code[2:];name='daily/'+vendor+'.parquet'
        p=plain_path(self.root/name);pin=self.pins[name]
        require(p.stat().st_size==pin['bytes'] and file_hash(p)==pin['sha256'],'SOURCE_CONTROL_ORIGINAL_BYTES')
        rows=pq.read_table(p).to_pylist()
        require(p.stat().st_size==pin['bytes'] and file_hash(p)==pin['sha256'],'SOURCE_CONTROL_ORIGINAL_CHANGED_DURING_READ')
        require([r['date'] for r in rows]==self.calendar and all(r['instrument']==vendor for r in rows),
                'SOURCE_CONTROL_ORIGINAL_GRID')
        return rows

    def eligibility_at(self,rows: list[dict[str,Any]],code: str,day: str) -> dict[str,Any]:
        offset=self.offsets[day];row=rows[offset];ipo=self.master[code].get('ipoDate')
        initial=bool(ipo and ipo>=self.calendar[0] and offset-bisect_left(self.calendar,ipo)<5)
        clean=(row.get('candidate') is True and row.get('list_state')=='LISTED' and row.get('tradestatus')=='1' and
               row.get('is_st')=='0' and row.get('score_eligible') is True and _valid_basis(row) and not initial)
        return dict(board='MAIN_BOARD',list_state=row.get('list_state'),risk_warning=row.get('is_st')!='0',
                    initial_listing=initial,eligible=clean,asof_session=day)

    def bind(self,calendar: list[str],instruments: list[str],quotes: Any,eligibility: dict,execution_sessions: list[str]) -> Any:
        import numpy as np
        import pandas as pd
        self.verify_unchanged()
        require(calendar==self.calendar and instruments==self.instruments,'SOURCE_CONTROL_COMPLETE_PARENT')
        grid=pd.MultiIndex.from_product([instruments,pd.to_datetime(calendar)],names=['instrument','datetime'])
        require(quotes.index.equals(grid) and set(quotes.columns)==set(raw_quote_shard(self.read_symbol(instruments[0]),calendar)),
                'SOURCE_CONTROL_FULL_QUOTE_GRID')
        require(set(eligibility)=={(day,code) for day in calendar for code in instruments},'SOURCE_CONTROL_FULL_ELIGIBILITY_GRID')
        for code in instruments:
            rows=self.read_symbol(code);expected=raw_quote_shard(rows,calendar)
            require(np.array_equal(quotes.xs(code,level='instrument')[expected.columns].to_numpy(),expected.to_numpy(),equal_nan=True),
                    'SOURCE_CONTROL_RAW_QUOTE_BINDING')
            require(all(eligibility[(day,code)]==self.eligibility_at(rows,code,day) for day in calendar),
                    'SOURCE_CONTROL_ELIGIBILITY_BINDING')
        self.verify_unchanged()
        return SourceControlAudit(self,execution_sessions)

    def valuation_controls(self,days: list[str]) -> Any:
        import pandas as pd
        require(set(days)<=set(self.calendar),'SOURCE_CONTROL_VALUATION_DAYS')
        selected=set(days);parts=[]
        for code in self.instruments:
            parts.extend(dict(datetime=pd.Timestamp(row['date']),instrument=code,candidate=row.get('candidate') is True,
                              list_state=row.get('list_state'),tradestatus=row.get('tradestatus'))
                         for row in self.read_symbol(code) if row['date'] in selected)
        return pd.DataFrame(parts).set_index(['datetime','instrument']).sort_index()

    def audit_raw_grid(self) -> dict[str,Any]:
        """Derive the entire mainboard quote/control grid without fitting or orders."""
        from .preparation import frame_pin
        self.verify_unchanged();grid=[]
        for offset,code in enumerate(self.instruments):
            rows=self.read_symbol(code);quotes=raw_quote_shard(rows,self.calendar)
            eligibility=[self.eligibility_at(rows,code,day) for day in self.calendar]
            grid.append(dict(instrument=code,source_daily_pin=self.pins['daily/'+code[:2].lower()+'.'+code[2:]+'.parquet'],
                sessions=len(rows),raw_quote_values_sha256=frame_pin(quotes),eligibility_id=digest(eligibility),
                observed_raw_closes=int(quotes['$close'].notna().sum()),
                blocked_buy_sessions=int((quotes['$buy_block']==1).sum()),
                blocked_sell_sessions=int((quotes['$sell_block']==1).sum())))
            if (offset+1)%100==0:print('source_grid_verified='+str(offset+1)+'/'+str(len(self.instruments)),flush=True)
        self.verify_unchanged()
        source=Path(__file__).resolve().parents[4]
        names=['src/qtrade/research/personal/source_controls.py','src/qtrade/research/personal/portfolio.py',
               'src/qtrade/research/personal/economic_readiness.py','src/qtrade/research/personal/study.py',
               'scripts/audit_personal_source_controls.py']
        body=dict(schema_version='qtrade.personal-raw-source-control-audit.v1',
            purpose='READONLY_OBSERVED_HISTORY_SOURCE_GRID_DIAGNOSTIC',source_controls_id=self.identity,
            dataset_id=self.readiness['dataset_id'],dataset_root=str(self.root),readiness_id=self.readiness['readiness_id'],
            source_file_pins=self.pins,parent_instruments=len(self.parent_instruments),
            mainboard_instruments=len(self.instruments),sessions=len(self.calendar),grid=grid,
            source_sha256={**self.readiness['source_sha256'],**{name:file_hash(source/name) for name in names}},
            total_instrument_sessions=sum(r['sessions'] for r in grid),
            factor_transition_requests=self.readiness['factor_transition_requests'],
            valuation_requests=self.readiness['valuation_requests'],physical_market_preparation_created=False,
            conditional_market_task_emitted=False,personal_economic_admission=False,historical_pit_certified=False,
            complete_corporate_action_coverage_certified=False,market_model_fitted_or_predicted=False,
            market_portfolio_run=False,services_started=False,live_trading_enabled=False)
        return {**body,'source_grid_audit_id':digest(body)}


class SourceControlAudit:
    def __init__(self,source: FixedSourceControls,execution_sessions: list[str]):
        self.source=source;self.execution_sessions=list(execution_sessions);self.sessions=[];self.rejections=[]
        self.action_evidence=None;self.holding_policy=None

    def _reject(self,reason: str,code: str,day: str,**details) -> None:
        context=dict(reason=reason,instrument=code,session=day,accepted_nav=None,**details)
        self.rejections.append(context)
        raise SourceControlRejected(context)

    def _check(self,code: str,day: str,phase: str,position: Any = None) -> dict[str,Any]:
        def reject(reason,**details):self._reject(reason,code,day,phase=phase,**details)
        rows=self.source.read_symbol(code);offset=self.source.offsets[day];row=rows[offset]
        events=[] if self.action_evidence is None else [e for e in self.action_evidence.events
                                                       if e.instrument==code and e.ex_session==day]
        if row.get('candidate') is not True or row.get('list_state')!='LISTED':
            reject('HELD_SOURCE_LIFECYCLE_UNKNOWN')
        if row.get('tradestatus') not in {'0','1'}:reject('HELD_SOURCE_TRADE_STATUS_UNKNOWN')
        if row.get('tradestatus')=='0':
            # A last observed mark is not an ex-reference. Until that combination
            # is supported, no rights mutation may bypass its missing basis.
            if events:reject('HELD_SOURCE_HALTED_ACTION_UNSUPPORTED',event_ids=sorted(e.event_id for e in events))
            if self.holding_policy is None:reject('HELD_SOURCE_HALT_POLICY_REQUIRED')
            if any(dynamic_pool._number(row.get(field)) is not None for field in dynamic_pool.PRICE_FIELDS):
                reject('HELD_SOURCE_HALTED_QUOTES_UNVERIFIED')
            return dict(instrument=code,state='CONFIRMED_HALT_REQUIRES_BOUNDED_NATIVE_MARK')
        if row.get('raw_valid') is not True or not dynamic_pool.valid_bar(row):reject('HELD_SOURCE_MARK_UNKNOWN')
        if not _valid_basis(row):reject('HELD_SOURCE_ADJUSTMENT_UNKNOWN')
        previous=next((r for r in reversed(rows[:offset]) if _valid_basis(r)),None)
        if previous is None:reject('HELD_SOURCE_PREVIOUS_BASIS_UNKNOWN')
        changed=abs(float(row['factor'])-float(previous['factor']))>1e-8
        result=dict(instrument=code,original_factor_changed=changed,previous_basis_session=previous['date'],
                    original_factor=row['factor'],previous_original_factor=previous['factor'],reference_mark_checked=False)
        if changed or events:
            from .observed_sources import MODE
            if self.action_evidence is None or self.action_evidence.information_mode!=MODE or not events:
                reject('HELD_ACTION_SOURCE_UNKNOWN',original_factor_changed=changed)
            self.action_evidence.verify_unchanged()
            ids={e.event_id for e in events}
            references=[r for r in self.action_evidence.references if set(r['event_ids'])==ids]
            if len(references)!=1:reject('HELD_SOURCE_REFERENCE_UNKNOWN')
            r=references[0]
            reference=((Decimal(str(previous['close']))-Decimal(r['cash_per_total_issued_share']))/
                       Decimal(r['share_multiplier'])).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
            preclose=dynamic_pool._number(row.get('preclose'))
            if preclose is None or Decimal(str(preclose))!=reference:
                reject('HELD_SOURCE_REFERENCE_CONFLICT',derived_reference_cny=str(reference),observed_preclose=preclose)
            if position is not None and code in position.get_stock_list() and position.get_stock_amount(code)>0:
                native_reference=((Decimal(str(position.get_stock_price(code)))-Decimal(r['cash_per_total_issued_share']))/
                                  Decimal(r['share_multiplier'])).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
                if native_reference!=reference:
                    reject('HELD_SOURCE_NATIVE_REFERENCE_CONFLICT',derived_reference_cny=str(reference),
                           native_reference_cny=str(native_reference))
            result.update(reference_mark_checked=True,derived_reference_cny=str(reference),reference_id=r['reference_id'],
                          event_ids=sorted(ids),factor_magnitude_certified=False)
        return result

    @staticmethod
    def _names(position: Any,action_bridge: Any,day: str) -> tuple[set[str],set[str]]:
        names={c for c in position.get_stock_list() if position.get_stock_amount(c)>0}
        pending={c for c,q in getattr(position,'bonus_receivable_shares',{}).items() if q>0}
        if action_bridge is not None:pending|=action_bridge.book.pending_entitlement_names(day)
        return names,pending

    def before_session(self,day: str,position: Any,action_evidence: Any,action_bridge: Any,holding_policy: Any) -> bool:
        require(day in self.execution_sessions and (not self.sessions or day>self.sessions[-1]['session']),
                'SOURCE_CONTROL_SESSION_ORDER')
        self.action_evidence=action_evidence;self.holding_policy=holding_policy
        names,pending=self._names(position,action_bridge,day)
        current={'session':day,'positive_names_before_changes':sorted(names),'pending_share_right_names':sorted(pending),
                 'checks':[],'new_risk_checks':[],'close_checks':[]}
        self.sessions.append(current)
        for code in sorted(names|pending):
            current['checks'].append(self._check(code,day,'BEFORE_SESSION_CHANGES',position))
        return any(row.get('state')=='CONFIRMED_HALT_REQUIRES_BOUNDED_NATIVE_MARK' for row in current['checks'])

    def before_buy(self,day: str,code: str,order_id: str,raw_shares: int) -> None:
        require(self.sessions and self.sessions[-1]['session']==day and type(raw_shares) is int and raw_shares>0,
                'SOURCE_CONTROL_BUY_SESSION')
        result=self._check(code,day,'BEFORE_NEW_RISK_FILL')
        self.sessions[-1]['new_risk_checks'].append(dict(**result,order_id=order_id,raw_shares=raw_shares))

    def _reconcile_buys(self,current: dict[str,Any],orders: list[dict[str,Any]]) -> None:
        fills=[(o['order_id'],o['instrument'],o['raw_shares']) for o in orders
               if o['session']==current['session'] and o['direction']==1 and o['raw_shares']>0]
        checks=[(r['order_id'],r['instrument'],r['raw_shares']) for r in current['new_risk_checks']]
        if sorted(fills)!=sorted(checks):
            self._reject('HELD_SOURCE_NEW_RISK_NOT_CHECKED','*',current['session'],
                         phase='BEFORE_CLOSING_MARK',actual_new_risk_fills=fills,checked_new_risk_fills=checks)

    def before_close(self,day: str,position: Any,action_bridge: Any,orders: list[dict[str,Any]]) -> None:
        require(self.sessions and self.sessions[-1]['session']==day and
                'positive_names_at_close' not in self.sessions[-1],'SOURCE_CONTROL_CLOSE_SESSION')
        current=self.sessions[-1];self._reconcile_buys(current,orders)
        names,pending=self._names(position,action_bridge,day)
        covered={r['instrument'] for r in current['checks']+current['new_risk_checks']}
        if not names|pending<=covered:
            self._reject('HELD_SOURCE_CLOSING_EXPOSURE_NOT_CHECKED','*',day,phase='BEFORE_CLOSING_MARK',
                         uncovered_names=sorted((names|pending)-covered))
        # Re-read original controls independently of pre-session and fill receipts.
        # The position reference was already changed on an ex-date, so never apply
        # the distribution to it a second time here.
        for code in sorted(names|pending):current['close_checks'].append(self._check(code,day,'BEFORE_CLOSING_MARK'))
        current.update(positive_names_at_close=sorted(names),pending_share_right_names_at_close=sorted(pending))

    def reconcile(self,snapshots: list[dict[str,Any]],orders: list[dict[str,Any]]) -> None:
        self.source.verify_unchanged()
        require(not self.rejections and [r['session'] for r in self.sessions]==self.execution_sessions and
                len(snapshots)==len(self.sessions),'SOURCE_CONTROL_SESSION_COVERAGE')
        previous=None
        for checked,snapshot in zip(self.sessions,snapshots,strict=True):
            self._reconcile_buys(checked,orders)
            expected=set() if previous is None else {c for c,q in previous['holdings'].items() if q>0}
            require(set(checked['positive_names_before_changes'])==expected,'SOURCE_CONTROL_PREVIOUS_POSITION_RECONCILIATION')
            pending=set() if previous is None else {c for c,q in previous.get('bonus_receivable_shares',{}).items() if q>0}
            require(pending<=set(checked['pending_share_right_names']), 'SOURCE_CONTROL_PENDING_RIGHTS_RECONCILIATION')
            closing={c for c,q in snapshot['holdings'].items() if q>0}
            rights={c for c,q in snapshot.get('bonus_receivable_shares',{}).items() if q>0}
            require(set(checked['positive_names_at_close'])==closing and
                    rights<=set(checked['pending_share_right_names_at_close']) and
                    {r['instrument'] for r in checked['close_checks']}==closing|set(checked['pending_share_right_names_at_close']),
                    'SOURCE_CONTROL_CLOSING_POSITION_RECONCILIATION')
            previous=snapshot

    def report(self) -> dict[str,Any]:
        body=dict(schema_version='qtrade.personal-held-source-controls.v1',source_controls_id=self.source.identity,
            dataset_id=self.source.readiness['dataset_id'],instruments=self.source.instruments,execution_sessions=self.execution_sessions,
            potential_factor_transition_count=len(self.source.readiness['factor_transition_requests']),sessions=self.sessions,rejections=self.rejections,
            complete_corporate_action_coverage_certified=False,factor_magnitude_certified=False,historical_pit_certified=False,
            meaning='ACTUAL_EXPOSURE_CONDITIONS_NOT_FULL_VENDOR_OR_PIT_COVERAGE',live_trading_enabled=False)
        return {**body,'source_control_audit_id':digest(body)}
