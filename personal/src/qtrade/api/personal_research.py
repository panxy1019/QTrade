"""Standalone authenticated personal diagnostic HTTP app; no account routes."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from qtrade.api import research_workflow as auth
from qtrade.research.data_versions import file_hash
from qtrade.research.personal_data_status import read_personal_data_status
from qtrade.research.personal_regulatory_replay import TEMPLATE_ID
from qtrade.research.personal_regulatory_service import (
    PersonalServiceProfile, load_private_identity, require_api_interpreter,
)
from qtrade.research.personal_regulatory_views import PersonalRegulatoryView
from qtrade.research.personal_regulatory_worker import worker_health

PREFIX = '/api/personal-research'


async def closed_json(request: Request, maximum: int = 1500) -> dict[str, Any]:
    auth._same_origin(request)
    if 'application/json' not in request.headers.get('content-type', ''):
        raise HTTPException(415, '请发送JSON研究请求')
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > maximum: raise HTTPException(413, '研究请求过大')
    def unique(items):
        if len(items) != len(dict(items)): raise ValueError('DUPLICATE_FIELD')
        return dict(items)
    try:
        value = json.loads(raw, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if type(value) is not dict: raise ValueError()
        return value
    except (ValueError, TypeError):
        raise HTTPException(422, '研究请求字段无效') from None


def create_app(profile: PersonalServiceProfile, private_path) -> FastAPI:
    require_api_interpreter(profile)
    identity = load_private_identity(profile, private_path)
    queue = profile.queue(identity['queue_key'])
    view = PersonalRegulatoryView(queue)
    if any(profile.body['source_sha256'].get(name) != file_hash(profile.source_root / name) for name in
           ['src/qtrade/api/personal_research.py', 'src/qtrade/research/personal_regulatory_views.py']):
        raise ValueError('PERSONAL_HTTP_SOURCE_PINS_REQUIRED')
    app = FastAPI(title='QTrade个人3万元研究', docs_url=None, redoc_url=None, openapi_url=None)

    def configured():
        values = profile.body
        allowed = {'QTRADE_RESEARCH_USER', 'QTRADE_RESEARCH_PASSWORD_HASH', 'QTRADE_RESEARCH_SESSION_KEY',
                   'QTRADE_RESEARCH_COOKIE_NAME', 'QTRADE_RESEARCH_SESSION_AUDIENCE', 'QTRADE_RESEARCH_ORIGIN'}
        if any((key.startswith('QTRADE_') and key not in allowed) or key.startswith(('BROKER_', 'MLFLOW_', 'QLIB_', 'VNPY_'))
               for key in os.environ):
            raise HTTPException(503, '个人研究环境含未准入设置')
        if not (file_hash(profile.path) == profile.sha256 and os.environ.get('LIVE_TRADING_ENABLED') == 'false' and
                auth.cookie_name() == values['cookie_name'] and auth.session_audience() == values['session_audience'] and
                os.environ.get('QTRADE_RESEARCH_ORIGIN') == values['browser_origin'] and
                os.environ.get('QTRADE_RESEARCH_USER') == identity['user'] and
                hmac.compare_digest(os.environ.get('QTRADE_RESEARCH_SESSION_KEY', ''), identity['session_key'])):
            raise HTTPException(503, '个人研究身份配置不一致')

    configured()

    def actor(request: Request):
        configured()
        return auth.actor(request)

    def owned(job_id: str, request: Request):
        user = actor(request)
        if queue.request(job_id)['submission']['actor'] != user:
            raise HTTPException(404, '未找到个人研究任务')
        return user

    def envelope(**fields):
        return {**fields, 'diagnostic_only': True, 'personal_economic_admission': False,
                'paper_admission': False, 'external_order_transmission': False, 'live_trading_enabled': False}

    @app.middleware('http')
    async def private_cache(request: Request, call_next):
        static_name = request.url.path.lstrip('/') or 'index.html'
        if not request.url.path.startswith(PREFIX) and static_name in profile.body['static_inventory']:
            expected = profile.body['static_inventory'][static_name]
            try:
                path = profile.scope.input_path(Path(profile.body['static_root']) / static_name)
                valid = path.stat().st_size == expected['bytes'] and file_hash(path) == expected['sha256']
            except (OSError, ValueError): valid = False
            if not valid:
                return JSONResponse(status_code=503, content={'detail': '个人研究静态构建校验未通过'})
        response = await call_next(request)
        if request.url.path.startswith(PREFIX): response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    @app.exception_handler(ValueError)
    async def integrity_error(request: Request, error: ValueError):
        # Never expose file paths, environment, body values, tokens or secrets.
        return JSONResponse(status_code=409, content={'detail': '研究任务状态或证据校验未通过'})

    @app.get(PREFIX + '/catalog')
    def catalog():
        configured()
        return envelope(schema_version='qtrade.personal-regulatory-catalog.v1', capital_cny='30000',
            max_positive_positions=5, universe='SH_SZ_MAINBOARD_ONLY', normal_holding_sessions=[5, 20],
            template_id=TEMPLATE_ID, template_label='C0：自有冻结预测精确重放',
            frozen_models=[], archive_contexts=[], theme_branches_enabled=False,
            fee_status='RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL', risk_status='RESEARCH_SCENARIO_NOT_USER_APPROVED',
            all_2026_observed=True, historical_pit_certified=False, profit_or_alpha_certified=False,
            parent_result_id=queue.parent['result_id'], parent_reference_id=queue.reference['reference_id'],
            worker=worker_health(profile, queue))

    @app.get(PREFIX + '/health')
    def health():
        configured()
        return envelope(schema_version='qtrade.personal-worker-health.v1', **worker_health(profile, queue))

    @app.get(PREFIX + '/data-status')
    def data_status():
        configured()
        return envelope(**read_personal_data_status(profile.runtime_root, source_root=profile.source_root,
                                                    source_sha256=profile.body['source_sha256']))

    @app.get(PREFIX + '/session')
    def session(request: Request):
        configured()
        try: user = auth.actor(request)
        except HTTPException as error:
            if error.status_code != 401: raise
            user = None
        return envelope(configured=True, authenticated=user is not None, user=user,
                        scope='PERSONAL_OBSERVED_HISTORY_DIAGNOSTIC')

    @app.post(PREFIX + '/login')
    async def login(request: Request, response: Response):
        configured()
        body = await closed_json(request)
        if set(body) != {'user', 'password'}: raise HTTPException(422, '研究登录字段无效')
        user, password = body['user'], body['password']
        valid = type(password) is str and 16 <= len(password) <= 256
        algorithm, rounds, salt, expected = identity['password_hash'].split('$')
        supplied = hashlib.pbkdf2_hmac('sha256', (password if valid else 'invalid').encode(), bytes.fromhex(salt), int(rounds)).hex()
        if not (algorithm == 'pbkdf2_sha256' and valid and hmac.compare_digest(supplied, expected) and user == identity['user']):
            raise HTTPException(401, '个人研究账户或密码错误')
        response.set_cookie(auth.cookie_name(), auth._session(user, int(time.time()) + 8 * 3600),
            max_age=8 * 3600, secure=profile.body['browser_origin'].startswith('https:'), httponly=True, samesite='strict', path='/')
        return envelope(authenticated=True, user=user, scope='PERSONAL_OBSERVED_HISTORY_DIAGNOSTIC')

    @app.post(PREFIX + '/logout')
    async def logout(request: Request, response: Response):
        configured(); auth._same_origin(request)
        response.delete_cookie(auth.cookie_name(), path='/')
        return envelope(authenticated=False)

    @app.post(PREFIX + '/jobs', status_code=202)
    async def submit(request: Request):
        user = actor(request)
        body = await closed_json(request)
        return envelope(**await run_in_threadpool(queue.submit, body, actor=user))

    @app.get(PREFIX + '/jobs')
    async def jobs(request: Request):
        user = actor(request)
        return envelope(schema_version='qtrade.personal-regulatory-jobs.v1', jobs=await run_in_threadpool(queue.jobs, actor=user))

    @app.get(PREFIX + '/jobs/{job_id}')
    async def job(job_id: str, request: Request):
        owned(job_id, request)
        status = await run_in_threadpool(queue.status, job_id)
        detail = await run_in_threadpool(view.detail, job_id) if status['state'] == 'COMPLETED' else None
        request_doc = queue.request(job_id)
        terminal = queue._root(job_id) / 'completion.json'
        reason = queue._read(terminal).get('reason') if terminal.exists() else None
        return envelope(schema_version='qtrade.personal-regulatory-job.v1', job=status, detail=detail,
                        submitted_at=request_doc['submitted_at'], terminal_reason=reason, worker=worker_health(profile, queue))

    @app.post(PREFIX + '/jobs/{job_id}/cancel')
    async def cancel(job_id: str, request: Request):
        owned(job_id, request)
        if await closed_json(request) != {}: raise HTTPException(422, '取消请求不接受参数')
        return envelope(**await run_in_threadpool(queue.cancel, job_id))

    @app.get(PREFIX + '/jobs/{job_id}/comparison')
    async def comparison(job_id: str, request: Request):
        owned(job_id, request)
        return await run_in_threadpool(view.comparison, job_id)

    @app.get(PREFIX + '/jobs/{job_id}/artifacts/{name:path}')
    async def download(job_id: str, name: str, request: Request):
        owned(job_id, request)
        raw, pin = await run_in_threadpool(view.artifact, job_id, name)
        filename = 'personal-30k-' + name.replace('/', '-')
        return Response(raw, media_type='application/octet-stream', headers={
            'Content-Disposition': 'attachment; filename="' + filename + '"', 'X-Artifact-SHA256': pin,
            'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})

    app.mount('/', StaticFiles(directory=profile.body['static_root'], html=True), name='personal-static')
    return app
