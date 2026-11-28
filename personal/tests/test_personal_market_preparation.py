"""Native computation on labelled synthetic originals; no market evidence."""
import json
import numpy as np
import pandas as pd
import pytest

from qtrade.research import library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.personal.market_preparation import build_market_preparation,load_market_preparation
from qtrade.research.personal.source_controls import FixedSourceControls
from test_personal_native_execution import market as market,native as native
from test_personal_source_controls import fixed_source,put

REVISION='c430ed9bf51cd23fb8f23ae73e8a1e4f6a4c1df4'


def fixture(market,tmp_path,*,gaps=False,shock=False,factor_jump=False):
    case=market();case.days=pd.bdate_range('2023-10-02',periods=100);case.sessions=[str(d.date()) for d in case.days]
    index=pd.MultiIndex.from_product([case.codes,case.days],names=['instrument','datetime'])
    quotes=pd.DataFrame(index=index)
    step=np.tile(np.arange(100),len(case.codes));symbol=np.repeat(np.arange(len(case.codes)),100)
    close=20+symbol+step*.01+np.sin(step*.21+symbol)*.2
    if shock:close=np.where(step>=83,close*.1,close)
    # These are synthetic original mainboard prices, not adjusted values or
    # Float32 provider projections. Declare legal cent quotes explicitly.
    close=np.round(close,2)
    for field in ['$open','$high','$low','$close','$vwap']:quotes[field]=close
    quotes['$volume']=1e7+step*1000+np.cos(step*.31)*500
    quotes['$amount']=quotes['$volume']*quotes['$close'];case.quotes=quotes
    segments={'train':[case.sessions[61],case.sessions[78]],'valid':[case.sessions[79],case.sessions[88]],
              'test':[case.sessions[89],case.sessions[-1]]}
    if gaps:segments={'train':[case.sessions[61],case.sessions[77]],'valid':[case.sessions[80],case.sessions[88]],
                      'test':[case.sessions[90],case.sessions[-1]]}
    proposal,scope,_=fixed_source(case,tmp_path,change=factor_jump,segments=segments,
                                factor_targets=case.codes if factor_jump else None,change_at=83)
    boundary=scope.read_only_roots[1]/'synthetic-boundaries.json'
    put(boundary,{'valid_from':'2023-01-01','valid_through':'2024-12-31','weekday_closures':[],
                  'purpose':'SYNTHETIC_SOFTWARE_FIXTURE_NOT_VERIFIED_EXCHANGE_CALENDAR'})
    controls=FixedSourceControls(proposal,scope)
    return case,controls,scope,boundary


def prepare(market,tmp_path,**kwargs):
    case,controls,scope,boundary=fixture(market,tmp_path,**kwargs);output=scope.runtime_root/'market-prep'
    receipt=build_market_preparation(controls,output,scope,boundary_calendar=boundary,
        boundary_sha256=file_hash(boundary),source_revision=REVISION)
    return case,controls,scope,boundary,output,receipt


def test_native9_full_parent_preparation_has_separate_hfq_features_raw_execution_and_purged_train(tmp_path,market):
    case,controls,scope,boundary,output,receipt=prepare(market,tmp_path)
    loaded=load_market_preparation(output,receipt['market_preparation_id'],controls,scope)
    assert receipt['physical_market_preparation_created'] is True
    assert receipt['market_model_fitted_or_predicted'] is receipt['personal_economic_admission'] is False
    assert receipt['mainboard_instruments']==case.codes and len(receipt['parent_instruments'])==7
    factors=pd.read_parquet(output/'factors.parquet')
    assert list(factors.columns)==list(library_factors.ALIASES) and len(factors)==700
    assert factors.loc[pd.to_datetime(receipt['uncomputed_feature_sessions'])].isna().all().all()
    code=case.codes[0];day=case.days[70];offset=70
    raw=pd.read_parquet(output/'raw-quotes'/f'{code}.parquet')
    feature=np.fromfile(output/'feature-provider/features'/code.lower()/'close.day.bin',dtype='<f4')[1:]
    assert raw.loc[day,'$factor']==1 and raw.loc[day,'$close']!=float(feature[offset])
    assert factors.loc[(day,code),'momentum60']==float(feature[offset]/feature[offset-60]-np.float32(1))
    views=loaded['component']['prepared']['views'];end=pd.Timestamp(controls.proposal['segments']['train'][1])
    assert views['label_endpoints'].reindex(views['fit_frame'].index).max()<=end
    assert views['fit_frame'].index.get_level_values('datetime').max()<=end
    state=np.load(output/'component-preparation/processor-state.npz',allow_pickle=False)
    assert np.allclose(state['mean'],np.nanmean(views['fit_frame']['feature'].to_numpy(),axis=0))
    assert receipt['boundary_calendar']['observed_bars_created'] is False
    assert not (output/'model').exists() and not (output/'account').exists()


@pytest.mark.parametrize('name',['factors.parquet','raw-quotes/SH600000.parquet','component-preparation/processor-state.npz'])
def test_changed_feature_quote_or_native_state_bytes_reject_before_task_or_model(tmp_path,market,name):
    _,controls,scope,_,output,receipt=prepare(market,tmp_path)
    path=output/name;path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='MARKET_PREPARATION_FILES_CHANGED'):
        load_market_preparation(output,receipt['market_preparation_id'],controls,scope)


def test_bad_boundary_pin_or_original_changes_reject_before_output_creation(tmp_path,market):
    _,controls,scope,boundary=fixture(market,tmp_path);output=scope.runtime_root/'market-prep'
    with pytest.raises(ValueError,match='MARKET_PREPARATION_BOUNDARY_PIN'):
        build_market_preparation(controls,output,scope,boundary_calendar=boundary,boundary_sha256='0'*64,source_revision=REVISION)
    assert not output.exists()
    path=controls.root/'daily/sh.600000.parquet';path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='SOURCE_CONTROL_ORIGINAL_BYTES'):
        build_market_preparation(controls,output,scope,boundary_calendar=boundary,boundary_sha256=file_hash(boundary),source_revision=REVISION)
    assert not output.exists()


def test_software_component_manifest_cannot_be_relabelled_as_market_preparation(tmp_path,market):
    _,controls,scope,_,output,receipt=prepare(market,tmp_path)
    path=output/'market-preparation.json';value=json.loads(path.read_text())
    value['purpose']='SOFTWARE_VALIDATION_ONLY';put(path,value)
    with pytest.raises(ValueError,match='MARKET_PREPARATION_SEAL'):
        load_market_preparation(output,receipt['market_preparation_id'],controls,scope)


def test_resealed_edited_admission_boolean_cannot_grant_economic_or_task_authority(tmp_path,market):
    from qtrade.research.personal.contract import digest
    _,controls,scope,_,output,_=prepare(market,tmp_path)
    path=output/'market-preparation.json';value=json.loads(path.read_text());value['personal_economic_admission']=True
    value['market_preparation_id']=digest({k:v for k,v in value.items() if k!='market_preparation_id'});put(path,value)
    with pytest.raises(ValueError,match='MARKET_PREPARATION_FLAGS'):
        load_market_preparation(output,value['market_preparation_id'],controls,scope)


def test_dedicated_preparation_cli_binds_fixed_originals_and_creates_no_model(tmp_path,market):
    import subprocess,sys
    from pathlib import Path
    case,controls,scope,boundary=fixture(market,tmp_path)
    proposal=scope.read_only_roots[1]/'proposal.json';put(proposal,controls.proposal)
    descriptor=scope.read_only_roots[1]/'scope.json'
    put(descriptor,dict(schema_version='qtrade.personal-market-preparation-scope.v1',runtime_root=str(scope.runtime_root),
        read_only_roots=[str(p) for p in scope.read_only_roots],protected_roots=[str(p) for p in scope.protected_roots]))
    source=Path(__file__).resolve().parents[1];output=scope.runtime_root/'cli-prep'
    command=[sys.executable,'-B',str(source/'scripts/prepare_personal_market.py'),
        '--scope',str(descriptor),'--scope-sha256',file_hash(descriptor),
        '--proposal',str(proposal),'--proposal-sha256',file_hash(proposal),
        '--boundary-calendar',str(boundary),'--boundary-sha256',file_hash(boundary),
        '--source-revision',REVISION,'--output',str(output)]
    completed=subprocess.run(command,cwd=source,capture_output=True,text=True,timeout=50)
    assert completed.returncode==0,completed.stderr
    value=json.loads((output/'market-preparation.json').read_text())
    assert value['mainboard_instruments']==case.codes and value['market_model_fitted_or_predicted'] is False
    assert not (output/'model').exists()


def test_declared_gaps_remain_uncomputed_even_when_native_date_query_returns_the_gap(tmp_path,market):
    case,_,_,_,output,receipt=prepare(market,tmp_path,gaps=True)
    factors=pd.read_parquet(output/'factors.parquet')
    for offset in [78,79,89]:
        assert case.sessions[offset] in receipt['uncomputed_feature_sessions']
        assert factors.loc[case.days[offset]].isna().all().all()


@pytest.mark.parametrize('change',['component_features','original_daily'])
def test_resealed_unrelated_software_component_or_changed_outer_originals_cannot_pass_market_binding(tmp_path,market,change):
    import shutil
    from qtrade.research.personal.contract import digest
    from qtrade.research.personal.preparation import prepare_personal_views
    from qtrade.research.personal.prepared_storage import write_preparation
    from qtrade.research.qlib_core.contract import inventory
    case,controls,scope,_,output,receipt=prepare(market,tmp_path)
    factors=pd.read_parquet(output/'factors.parquet');daily=pd.read_parquet(output/'daily-inputs.parquet')
    if change=='component_features':factors[:]=777.0
    else:
        daily.loc[(daily['instrument']==case.codes[0]) & (daily['date']==case.sessions[70]),'hfq_open']+=1
        daily.to_parquet(output/'daily-inputs.parquet')
    forged=prepare_personal_views(factors=factors,daily=daily,calendar=case.sessions,segments=controls.proposal['segments'],
        factor_ids=list(library_factors.ALIASES),processor_recipe_id=controls.proposal['processor_recipe_id'])
    component=scope.runtime_root/'forged-component';fake=write_preparation(forged,component,scope)
    for p in component.iterdir():
        assert p.is_file() and (output/'component-preparation'/p.name).is_file()
        shutil.copyfile(p,output/'component-preparation'/p.name)
    receipt['component_preparation_id']=fake['preparation_id']
    receipt['files']=inventory(output,excluded=('market-preparation.json',))
    receipt['market_preparation_id']=digest({k:v for k,v in receipt.items() if k!='market_preparation_id'})
    put(output/'market-preparation.json',receipt)
    with pytest.raises(ValueError,match='MARKET_PREPARATION_(COMPONENT|ORIGINAL_DAILY)'):
        load_market_preparation(output,receipt['market_preparation_id'],controls,scope)


def test_self_resealed_processor_arrays_must_still_match_original_purged_train_statistics(tmp_path,market):
    from qtrade.research.personal.contract import digest
    from qtrade.research.qlib_core.contract import inventory
    _,controls,scope,_,output,receipt=prepare(market,tmp_path)
    component=output/'component-preparation';state=component/'processor-state.npz'
    with np.load(state,allow_pickle=False) as arrays:values={k:arrays[k].copy() for k in arrays.files}
    values['mean']+=1;np.savez(state,**values)
    recipe=json.loads((component/'processor-recipe.json').read_text());recipe['state_sha256']=file_hash(state)
    recipe['receipt_id']=digest({k:v for k,v in recipe.items() if k!='receipt_id'});put(component/'processor-recipe.json',recipe)
    manifest=json.loads((component/'manifest.json').read_text());manifest['files']=inventory(component,excluded=('manifest.json',))
    manifest['preparation_id']=digest({k:v for k,v in manifest.items() if k!='preparation_id'});put(component/'manifest.json',manifest)
    receipt['component_preparation_id']=manifest['preparation_id'];receipt['files']=inventory(output,excluded=('market-preparation.json',))
    receipt['market_preparation_id']=digest({k:v for k,v in receipt.items() if k!='market_preparation_id'});put(output/'market-preparation.json',receipt)
    with pytest.raises(ValueError,match='MARKET_PREPARATION_COMPONENT_TRAIN_STATE'):
        load_market_preparation(output,receipt['market_preparation_id'],controls,scope)


@pytest.mark.parametrize('dtype',['float32','float64'])
def test_native_signed_nan_survives_parquet_with_the_exact_stored_input_identity(tmp_path,market,monkeypatch,dtype):
    from qtrade.research.personal import market_preparation as module
    from qtrade.research.personal.preparation import frame_pin
    original=module._native_values
    observed=[]

    def signed_missing(*args,**kwargs):
        frame=original(*args,**kwargs)
        column=frame.columns[0]
        values=frame[column].to_numpy(dtype=dtype,copy=True)
        values[0]=-np.nan
        frame[column]=values
        assert np.signbit(frame.iloc[0,0])
        observed.append(frame.copy())
        return frame

    monkeypatch.setattr(module,'_native_values',signed_missing)
    _,controls,scope,_,output,receipt=prepare(market,tmp_path)
    loaded=load_market_preparation(output,receipt['market_preparation_id'],controls,scope)
    factors=pd.read_parquet(output/'factors.parquet')
    expected=observed[0]
    actual=factors.loc[expected.index,expected.columns]
    assert np.array_equal(actual.to_numpy(),expected.to_numpy(),equal_nan=True)
    assert pd.isna(actual.iloc[0,0]) and not np.signbit(actual.iloc[0,0])
    assert loaded['component']['prepared']['receipt']['source_feature_values_sha256']==frame_pin(factors)
    assert receipt['market_model_fitted_or_predicted'] is receipt['personal_economic_admission'] is False
