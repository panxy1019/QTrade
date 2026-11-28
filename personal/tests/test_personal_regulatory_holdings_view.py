"""Display exact registered holdings and FIFO provenance; never infer missing lots."""
from hashlib import sha256
import json

import pytest

from qtrade.research.personal_regulatory_views import PersonalRegulatoryView
from test_personal_native_execution import market as market, native as native
from test_personal_regulatory_views import completed_case


@pytest.mark.parametrize('factor_jump', [False, True])
def test_native_holdings_prices_and_fifo_stay_pinned_or_unknown(tmp_path, market, monkeypatch, factor_jump):
    queue, job, _ = completed_case(market, tmp_path, monkeypatch, factor_jump=factor_jump)
    root = queue.runs / job
    before = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    view = PersonalRegulatoryView(queue)
    detail = view.detail(job)
    for segment, projected in detail['segments'].items():
        name = 'completed-close-prefix.json' if projected['completed_prefix_only'] else 'positions.json'
        rows = json.loads((root / segment / name).read_bytes())['positions']
        for point, row in zip(projected['points'], rows, strict=True):
            assert point['holdings'] == row['holdings']
            assert point['close_prices'] == {code: str(price) for code, price in row['close_prices'].items()}
            assert len(point['holdings']) == point['holdings_count'] <= 5
        fifo = root / segment / 'fifo.json'
        if fifo.is_file():
            audit = json.loads(fifo.read_bytes())
            assert projected['holding_audit'] == dict(closed=audit['closed'], right_censored=audit['right_censored'],
                                                      source_sha256=sha256(fifo.read_bytes()).hexdigest())
        else:
            assert projected['holding_audit'] is None
        if projected['completed_prefix_only']:
            assert projected['full_period_metrics'] is None
    assert before == {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    (tmp_path / 'synthetic-public-view.json').write_text(json.dumps(detail), encoding='utf-8')
    (tmp_path / 'synthetic-public-comparison.json').write_text(json.dumps(view.comparison(job)), encoding='utf-8')


def test_native_fifo_tamper_cannot_publish_age_projection(tmp_path, market, monkeypatch):
    queue, job, _ = completed_case(market, tmp_path, monkeypatch)
    fifo = queue.runs / job / 'valid/fifo.json'
    fifo.write_bytes(fifo.read_bytes() + b' ')
    with pytest.raises(ValueError, match='ARTIFACT_BYTES_CHANGED'):
        PersonalRegulatoryView(queue).detail(job)
