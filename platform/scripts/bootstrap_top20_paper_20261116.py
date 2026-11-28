"""Prepare one recent native model and start the explicitly authorized new PAPER account."""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def write(path,value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2)


def main():
    plan_path = Path(sys.argv[1])
    plan = read(plan_path)
    api_port = plan['api_port']
    if type(api_port) is not int or not 1024 <= api_port <= 65535:
        raise ValueError('TOP20_API_PORT_REQUIRED')
    root,source = Path(plan['root']),Path(plan['source'])
    model_root = root/'model-research'
    model_root.mkdir()
    prepared = model_root/'prepared-native9-v1'
    spec_path = model_root/'preparation-spec.json'
    write(spec_path,plan['model_spec'])
    environment = {**os.environ,'PYTHONPATH':str(source/'src')+':'+str(source),
        'LIVE_TRADING_ENABLED':'false','PYTHONDONTWRITEBYTECODE':'1','PYTHONHASHSEED':'0',
        'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
        'QTRADE_RESEARCH_DEPENDENCY_ROOT':plan['dependency_overlay']['root'],
        'QTRADE_RESEARCH_DEPENDENCY_MANIFEST_SHA256':plan['dependency_overlay']['manifest_sha256']}
    write(root/'bootstrap-started.json',{'started_at':datetime.now(UTC).isoformat(),
        'pid':os.getpid(),'plan_sha256':hashlib.sha256(plan_path.read_bytes()).hexdigest()})

    def invoke(name,command):
        began = datetime.now(UTC).isoformat()
        with (root/(name+'.stdout.log')).open('xb') as output, (root/(name+'.stderr.log')).open('xb') as error:
            process = subprocess.run(command,cwd=source,env=environment,stdin=subprocess.DEVNULL,
                stdout=output,stderr=error,start_new_session=True)
        write(root/(name+'.execution.json'),{'started_at':began,'ended_at':datetime.now(UTC).isoformat(),
            'returncode':process.returncode,'command':command})
        return process.returncode

    command = [sys.executable,'-B','-P','-m','scripts.prepare_qlib_core','prepare',
        '--dataset-root',plan['dataset_root'],'--output',str(prepared),'--spec',str(spec_path),
        '--source-revision',plan['source_revision'],'--scope','full','--feature-set','native9']
    if invoke('prepare',command):
        write(root/'bootstrap-result.json',{'state':'PREPARATION_FAILED','model_fit_attempts':0})
        return
    preparation = read(prepared/'preparation.json')
    spec = {**plan['model_spec'],'preparation_root':str(prepared),
        'preparation_sha256':hashlib.sha256((prepared/'preparation.json').read_bytes()).hexdigest(),
        'factor_ids':preparation['feature_sets']['native9']['factor_ids']}
    spec_path = model_root/'frozen-spec.json'
    write(spec_path,spec)
    write(model_root/'fit-declaration.json',{'frozen_at':datetime.now(UTC).isoformat(),
        'spec_sha256':hashlib.sha256(spec_path.read_bytes()).hexdigest(),'maximum_new_fits':1})
    command = [sys.executable,'-B','-P','-m','scripts.run_qlib_core','run',
        '--dataset-root',plan['dataset_root'],'--spec',str(spec_path),
        '--output-root',str(model_root/'run'),'--source-revision',plan['source_revision']]
    if invoke('fit',command):
        write(root/'bootstrap-result.json',{'state':'MODEL_RUN_FAILED','model_fit_attempts':1})
        return
    request = {**plan['paper_request'],'model_run_root':str(model_root/'run'),
        'source_manifest_sha256':hashlib.sha256((root/'source-manifest.json').read_bytes()).hexdigest()}
    request_path = root/'account-request.json'
    write(request_path,request)
    actor = plan['actor']
    account = root/'account'
    command = [sys.executable,'-B','-P','-m','scripts.run_daily_top20_paper','create',
        '--root',str(account),'--request',str(request_path),'--actor',actor]
    if invoke('account-create',command):
        write(root/'bootstrap-result.json',{'state':'ACCOUNT_CREATE_FAILED','model_fit_attempts':1})
        return
    children = {}
    for role,arguments in (
        ('paper',['run','--actor',actor]),('api',['serve','--port',str(api_port)])):
        command = [sys.executable,'-B','-P','-m','scripts.run_daily_top20_paper',
            *arguments,'--root',str(account)]
        with (root/(role+'.stdout.log')).open('xb') as output, (root/(role+'.stderr.log')).open('xb') as error:
            process = subprocess.Popen(command,cwd=source,env=environment,stdin=subprocess.DEVNULL,
                stdout=output,stderr=error,start_new_session=True)
        fields = Path('/proc',str(process.pid),'stat').read_text().rsplit(')',1)[1].split()
        children[role] = {'pid':process.pid,'start':fields[19],'command':command}
    write(root/'bootstrap-result.json',{'state':'NEW_TOP20_PAPER_PROCESSES_STARTED',
        'model_fit_attempts':1,'children':children,'first_session':request['first_session'],
        'created_at':datetime.now(UTC).isoformat(),'live_trading_enabled':False})


if __name__ == '__main__':
    main()
