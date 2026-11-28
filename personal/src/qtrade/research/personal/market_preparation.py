"""Fixed-source observed-history preparations, separate from software tasks.

Reuse the reviewed nine factor definitions, Decimal scorers, Qlib expression
provider, personal H5 views and immutable processor storage. The new wrapper
binds those calculation components to all original mainboard files. It permits
conditional historical diagnostics, never certifies PIT or an economic result.
"""
from __future__ import annotations

from importlib import import_module
import hashlib
import inspect
from pathlib import Path
import re
import sys
from typing import Any

from qtrade.research import library_factors
from qtrade.research.combinatorial_data import (
    _write_provider_calendars,_write_provider_symbol,legacy_factors,normalize_quotes,
)
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_adapter import calendar_boundary_tail
from qtrade.research.qlib_core.contract import inventory,read_json,write_once

from .contract import digest
from .fees import require
from .preparation import frame_pin,prepare_personal_views
from .prepared_storage import StorageScope,load_preparation,write_preparation
from .source_controls import FixedSourceControls,raw_quote_shard

SCHEMA='qtrade.personal-market-preparation.v1'
PURPOSE='PREDECLARED_OBSERVED_HISTORY_RESEARCH_SCENARIO'
DAILY_COLUMNS=['date','instrument','hfq_open','candidate','adjustment_valid','raw_valid','score_eligible','is_st','tradestatus']
# Existing Windows test installation has exactly the same reviewed files with
# CRLF endings. Keep both byte identities closed; never edit the old LF pins.
WINDOWS_NATIVE_SOURCES={
    'qlib.contrib.data.loader':'472f9dc84abd20d7a662c12d66ec49edc09a66a6ca9b30deb1ae083ec00d0a6e',
    'qlib.data.data':'cf02f3c2735f532f25c13d6a82e91c8fb6360b507c95bce5934600d892425313',
    'qlib.data.ops':'6f78562448aaeca33375274e2406368a619744d4ca25733837e7463369858691',
}


def source_pins() -> dict[str,str]:
    from .prepared_storage import source_pins as component_pins
    root=Path(__file__).resolve().parents[4]
    names=['src/qtrade/research/personal/market_preparation.py','src/qtrade/research/personal/source_controls.py',
           'src/qtrade/research/personal/economic_readiness.py','src/qtrade/research/personal/study.py',
           'src/qtrade/research/combinatorial_data.py','src/qtrade/research/library_factors.py',
           'src/qtrade/research/factors.py','src/qtrade/research/qlib_adapter.py',
           'scripts/prepare_personal_market.py']
    return {**component_pins(),**{name:file_hash(root/name) for name in names}}


def _native_sources() -> dict[str,str]:
    require(import_module('qlib').__version__=='0.9.7','MARKET_PREPARATION_QLIB097')
    pins={name:file_hash(Path(inspect.getfile(import_module(name)))) for name in library_factors.NATIVE_SOURCES}
    windows=(sys.platform=='win32' and pins==WINDOWS_NATIVE_SOURCES and all(
        hashlib.sha256(Path(inspect.getfile(import_module(name))).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected
        for name,expected in library_factors.NATIVE_SOURCES.items()))
    require(pins==library_factors.NATIVE_SOURCES or windows,'MARKET_PREPARATION_NATIVE_EXPRESSIONS')
    return pins


def _daily_fields(rows: list[dict[str,Any]],source: FixedSourceControls,code: str) -> Any:
    import pandas as pd
    fields=pd.DataFrame(rows)[DAILY_COLUMNS].copy();fields['instrument']=code
    fields['initial_listing']=[source.eligibility_at(rows,code,d)['initial_listing'] for d in source.calendar]
    return fields


def _native_values(provider: Path,codes: list[str],decisions: list[str],definitions: list[dict[str,Any]]) -> Any:
    import pandas as pd
    import_module('qlib').init(provider_uri=str(provider),region='cn',kernels=1,expression_cache=None,dataset_cache=None)
    chunks=[]
    for start in range(0,len(decisions),64):
        days=decisions[start:start+64]
        for offset in range(0,len(codes),100):
            batch=codes[offset:offset+100]
            frame=import_module('qlib.data').D.features(batch,[d['expression'] for d in definitions],
                                                       start_time=days[0],end_time=days[-1])
            require(frame.index.is_unique,'MARKET_PREPARATION_EXPRESSION_DUPLICATES')
            grid=pd.MultiIndex.from_product([pd.to_datetime(days),batch],names=['datetime','instrument'])
            # Native closed intervals also return undeclared gaps between train,
            # valid and test. Keep exactly this chunk's declared sessions.
            chunks.append(frame.reorder_levels(['datetime','instrument']).reindex(grid))
        print(f'market_native_sessions={min(start+64,len(decisions))}/{len(decisions)}',flush=True)
    result=pd.concat(chunks).sort_index();result.columns=[d['alias'] for d in definitions]
    return result


def _verify_provider_shard(provider: Path,code: str,expected: Any) -> None:
    import numpy as np
    for field in expected:
        p=provider/'features'/code.lower()/(field[1:]+'.day.bin')
        observed=np.fromfile(p,dtype='<f4')
        require(len(observed)==len(expected)+1 and observed[0]==0 and
                np.array_equal(observed[1:],expected[field].to_numpy(dtype='float32'),equal_nan=True),
                'MARKET_PREPARATION_PROVIDER_ORIGINAL_BINDING')


def build_market_preparation(source: FixedSourceControls,output: Path,scope: StorageScope,*,
                             boundary_calendar: Path,boundary_sha256: str,source_revision: str) -> dict[str,Any]:
    import numpy as np
    import pandas as pd

    require(type(source) is FixedSourceControls and re.fullmatch('[a-f0-9]{40}',source_revision) is not None,
            'MARKET_PREPARATION_SOURCE')
    scope.input_path(source.root)
    for name in ['coverage_audit','h5_audit']:scope.input_path(Path(source.proposal[name]['path']))
    boundary=scope.input_path(boundary_calendar)
    require(file_hash(boundary)==boundary_sha256,'MARKET_PREPARATION_BOUNDARY_PIN')
    calendar,codes=source.calendar,source.instruments
    segments=source.proposal['segments']
    decisions=[d for d in calendar if any(a<=d<=z for a,z in segments.values())]
    require(decisions,'MARKET_PREPARATION_EMPTY_WINDOW')
    future=calendar_boundary_tail(calendar[-1],read_json(boundary))
    source.verify_unchanged();code_pins=source_pins();native_pins=_native_sources()
    output=scope.destination(output,fresh=True);output.mkdir()
    feature_provider=output/'feature-provider';raw_provider=output/'raw-provider'
    for provider in [feature_provider,raw_provider]:
        _write_provider_calendars(provider,calendar,future)
        (provider/'instruments').mkdir()
        (provider/'instruments/all.txt').write_text(''.join(f'{c}\t{calendar[0]}\t{calendar[-1]}\n' for c in codes),encoding='ascii')
    (output/'raw-quotes').mkdir()
    definitions=library_factors.library_definitions(source_revision=source_revision)
    legacy=[d for d in definitions if d['alias'] in library_factors.ALIASES[:3]]
    native=[d for d in definitions if d['alias'] not in library_factors.ALIASES[:3]]
    factor_parts=[];daily_parts=[]
    for offset,code in enumerate(codes):
        rows=source.read_symbol(code);daily=pd.DataFrame(rows)
        _write_provider_symbol(feature_provider,code,normalize_quotes(daily,calendar))
        raw=raw_quote_shard(rows,calendar);_write_provider_symbol(raw_provider,code,raw)
        raw.to_parquet(output/'raw-quotes'/f'{code}.parquet')
        old=legacy_factors(daily,calendar,legacy,decisions);old['instrument']=code
        factor_parts.append(old.reset_index().set_index(['datetime','instrument']))
        daily_parts.append(_daily_fields(rows,source,code))
        if (offset+1)%100==0:print(f'market_source_shards={offset+1}/{len(codes)}',flush=True)
    values=_native_values(feature_provider,codes,decisions,native)
    computed=pd.concat([pd.concat(factor_parts).sort_index(),values],axis=1).reindex(columns=library_factors.ALIASES)
    computed_grid=pd.MultiIndex.from_product([pd.to_datetime(decisions),codes],names=['datetime','instrument'])
    require(computed.index.equals(computed_grid) and not np.isinf(computed.to_numpy()).any(),
            'MARKET_PREPARATION_COMPUTED_GRID')
    # Retain every original calendar/name. Outside the predeclared windows features
    # are explicitly uncomputed NaNs, never synthetic observations or fit rows.
    grid=pd.MultiIndex.from_product([pd.to_datetime(calendar),codes],names=['datetime','instrument'])
    factors=computed.reindex(grid);daily=pd.concat(daily_parts,ignore_index=True)
    factors.to_parquet(output/'factors.parquet');daily.to_parquet(output/'daily-inputs.parquet')
    # Parquet represents every missing float as null and restores a canonical
    # NaN. Bind views to those persisted inputs before hashing or fitting; native
    # expression NaN sign/payload bits must not create an unrepeatable receipt.
    # Finite values, dtypes and missing positions still undergo original replay.
    factors=pd.read_parquet(output/'factors.parquet');daily=pd.read_parquet(output/'daily-inputs.parquet')
    prepared=prepare_personal_views(factors=factors,daily=daily,calendar=calendar,segments=segments,
        factor_ids=list(library_factors.ALIASES),processor_recipe_id=source.proposal['processor_recipe_id'])
    component=write_preparation(prepared,output/'component-preparation',scope)
    source.verify_unchanged()
    require(source_pins()==code_pins and _native_sources()==native_pins and file_hash(boundary)==boundary_sha256,
            'MARKET_PREPARATION_INPUT_CHANGED')
    body=dict(schema_version=SCHEMA,purpose=PURPOSE,source_controls_id=source.identity,dataset_id=source.readiness['dataset_id'],
        source_root=str(source.root),source_original_pins=source.pins,proposal=source.proposal,
        parent_instruments=source.parent_instruments,mainboard_instruments=codes,calendar=calendar,
        materialized_inference_sessions=decisions,uncomputed_feature_sessions=sorted(set(calendar)-set(decisions)),
        feature_set_id='native9',source_revision=source_revision,factor_definitions=definitions,
        processor_recipe_id=source.proposal['processor_recipe_id'],
        feature_price_basis='FIRST_POSITIVE_HFQ_CLOSE_NORMALIZED_FLOAT32_PROVIDER',
        execution_price_basis='ORIGINAL_RAW_CNY_FACTOR1_SHARE_UNITS_WITH_SEPARATE_ORIGINAL_CONTROLS',
        boundary_calendar={'path':str(boundary),'sha256':boundary_sha256,'planned_sessions':future,'observed_bars_created':False},
        component_preparation_id=component['preparation_id'],source_sha256=code_pins,native_source_sha256=native_pins,
        native_expression_source_policy='EXACT_REVIEWED_LF_OR_CLOSED_WIN32_CRLF_BYTES',
        files=inventory(output),physical_market_preparation_created=True,market_model_fitted_or_predicted=False,
        personal_economic_admission=False,historical_pit_certified=False,complete_corporate_action_coverage_certified=False,
        market_task_emitted=False,services_started=False,live_trading_enabled=False,
        limitations=['COMPONENT_SOFTWARE_STORAGE_IS_NOT_MARKET_AUTHORITY',
            'FUTURE_LABEL_ENDPOINTS_PURGED_FROM_TRAIN_NOT_FROM_CAUSAL_SCORE_ROWS',
            'ACTUAL_EXPOSURE_SOURCE_VALUATION_AND_ECONOMIC_GATES_REQUIRED_BY_SEPARATE_TASK',
            'ALL_2026_IS_PREVIOUSLY_OBSERVED_HISTORY_FEES_AND_RISK_REMAIN_RESEARCH_SCENARIOS'])
    result={**body,'market_preparation_id':digest(body)}
    write_once(output/'market-preparation.json',result)
    load_market_preparation(output,result['market_preparation_id'],source,scope)
    return result


def load_market_preparation(root: Path,expected_id: str,source: FixedSourceControls,scope: StorageScope) -> dict[str,Any]:
    import numpy as np
    import pandas as pd
    source.verify_unchanged();root=scope.input_path(root);value=read_json(root/'market-preparation.json')
    require(value.get('schema_version')==SCHEMA and value.get('purpose')==PURPOSE and
            value.get('market_preparation_id')==expected_id==digest({k:v for k,v in value.items() if k!='market_preparation_id'}),
            'MARKET_PREPARATION_SEAL')
    require(value['source_controls_id']==source.identity and value['source_original_pins']==source.pins and
            value['source_root']==str(source.root) and digest(value['proposal'])==digest(source.proposal) and
            value['parent_instruments']==source.parent_instruments and value['mainboard_instruments']==source.instruments and
            value['calendar']==source.calendar,'MARKET_PREPARATION_PARENT_BINDING')
    require(value.get('physical_market_preparation_created') is True and all(value.get(k) is False for k in
            ['market_model_fitted_or_predicted','personal_economic_admission','historical_pit_certified',
             'complete_corporate_action_coverage_certified','market_task_emitted','services_started','live_trading_enabled']),
            'MARKET_PREPARATION_FLAGS')
    require(value['source_sha256']==source_pins() and value['native_source_sha256']==_native_sources(),
            'MARKET_PREPARATION_SOURCE_CHANGED')
    require(value['files']==inventory(root,excluded=('market-preparation.json',)),'MARKET_PREPARATION_FILES_CHANGED')
    boundary=scope.input_path(Path(value['boundary_calendar']['path']))
    require(file_hash(boundary)==value['boundary_calendar']['sha256'] and
            calendar_boundary_tail(source.calendar[-1],read_json(boundary))==value['boundary_calendar']['planned_sessions'],
            'MARKET_PREPARATION_BOUNDARY_CHANGED')
    calendar,codes=source.calendar,source.instruments
    definitions=library_factors.library_definitions(source_revision=value['source_revision'])
    require(digest(value['factor_definitions'])==digest(definitions) and value['feature_set_id']=='native9' and
            value['processor_recipe_id']==source.proposal['processor_recipe_id'],'MARKET_PREPARATION_RECIPE_BINDING')
    decisions=[d for d in calendar if any(a<=d<=z for a,z in source.proposal['segments'].values())]
    require(value['materialized_inference_sessions']==decisions and
            value['uncomputed_feature_sessions']==sorted(set(calendar)-set(decisions)),
            'MARKET_PREPARATION_WINDOW_BINDING')
    factors=pd.read_parquet(root/'factors.parquet');daily=pd.read_parquet(root/'daily-inputs.parquet')
    grid=pd.MultiIndex.from_product([pd.to_datetime(calendar),codes],names=['datetime','instrument'])
    require(factors.index.equals(grid) and list(factors.columns)==list(library_factors.ALIASES) and
            not np.isinf(factors.to_numpy()).any() and
            factors.loc[pd.to_datetime(value['uncomputed_feature_sessions'])].isna().all().all(),
            'MARKET_PREPARATION_FEATURE_GRID')
    require(list(daily.columns)==DAILY_COLUMNS+['initial_listing'] and len(daily)==len(grid) and
            daily.index.equals(pd.RangeIndex(len(daily))) and daily['instrument'].unique().tolist()==codes,
            'MARKET_PREPARATION_ORIGINAL_DAILY_GRID')
    by_code=dict(tuple(daily.groupby('instrument',sort=False)))
    legacy=[d for d in definitions if d['alias'] in library_factors.ALIASES[:3]]
    native=[d for d in definitions if d['alias'] not in library_factors.ALIASES[:3]]
    for provider in [root/'feature-provider',root/'raw-provider']:
        require((provider/'calendars/day.txt').read_text().splitlines()==calendar and
                (provider/'calendars/day_future.txt').read_text().splitlines()==calendar+value['boundary_calendar']['planned_sessions'] and
                (provider/'instruments/all.txt').read_text()==''.join(f'{c}\t{calendar[0]}\t{calendar[-1]}\n' for c in codes),
                'MARKET_PREPARATION_PROVIDER_CALENDAR')
    for offset,code in enumerate(codes):
        rows=source.read_symbol(code)
        require(by_code[code].reset_index(drop=True).equals(_daily_fields(rows,source,code)),
                'MARKET_PREPARATION_ORIGINAL_DAILY_BINDING')
        raw=raw_quote_shard(rows,calendar)
        require(pd.read_parquet(root/'raw-quotes'/f'{code}.parquet').equals(raw),'MARKET_PREPARATION_RAW_QUOTE_BINDING')
        _verify_provider_shard(root/'raw-provider',code,raw)
        original=pd.DataFrame(rows);_verify_provider_shard(root/'feature-provider',code,normalize_quotes(original,calendar))
        expected=legacy_factors(original,calendar,legacy,decisions)
        require(np.array_equal(factors.xs(code,level='instrument').loc[pd.to_datetime(decisions),expected.columns].to_numpy(),
                               expected.to_numpy(),equal_nan=True),'MARKET_PREPARATION_ORIGINAL_FACTOR_BINDING')
        if (offset+1)%100==0:print(f'market_originals_rechecked={offset+1}/{len(codes)}',flush=True)
    native_values=_native_values(root/'feature-provider',codes,decisions,native)
    require(np.array_equal(factors.loc[native_values.index,native_values.columns].to_numpy(),native_values.to_numpy(),equal_nan=True),
            'MARKET_PREPARATION_NATIVE_FACTOR_BINDING')
    derived=prepare_personal_views(factors=factors,daily=daily,calendar=calendar,segments=source.proposal['segments'],
        factor_ids=list(library_factors.ALIASES),processor_recipe_id=source.proposal['processor_recipe_id'])
    loaded=load_preparation(root/'component-preparation',value['component_preparation_id'],scope)
    require(loaded['prepared']['receipt']['mainboard_instruments']==source.instruments and
            loaded['prepared']['receipt']['calendar']==source.calendar and
            loaded['prepared']['spec']['segments']==source.proposal['segments'] and
            loaded['prepared']['spec']['factor_ids']==list(library_factors.ALIASES),'MARKET_PREPARATION_COMPONENT_BINDING')
    receipt=loaded['prepared']['receipt']
    require(receipt['source_feature_values_sha256']==frame_pin(factors) and receipt['source_daily_values_sha256']==frame_pin(daily) and
            receipt==derived['receipt'],'MARKET_PREPARATION_COMPONENT_ORIGINAL_BINDING')
    # Recompute train statistics, without fitting/restoring a second processor.
    # The component's safe arrays must originate from these exact purged rows.
    train=derived['views']['fit_frame']['feature'].to_numpy()
    mean=np.nanmean(train,axis=0);scale=np.nanstd(train,axis=0);ignore=scale==0
    mean[ignore]=0;scale[ignore]=1
    norm=loaded['normalizer']
    require(np.array_equal(norm.mean_train,mean,equal_nan=True) and
            np.array_equal(norm.std_train,scale,equal_nan=True) and np.array_equal(norm.ignore,ignore),
            'MARKET_PREPARATION_COMPONENT_TRAIN_STATE')
    source.verify_unchanged()
    require(value['files']==inventory(root,excluded=('market-preparation.json',)),'MARKET_PREPARATION_FILES_CHANGED_DURING_LOAD')
    return dict(root=root,manifest=value,component=loaded,source_controls=source)
