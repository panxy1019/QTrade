import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const html = readFileSync(new URL('./dashboard.html', import.meta.url), 'utf8');
const script = html.match(/<script>([\s\S]+)<\/script>/)[1];
const statusPath = '/dashboards/top20/api/status';
const reportPath = '/dashboards/top20/api/profitability';
const personalPath = '/dashboards/api/personal';
const session = '2026-02-10';
const earlier = '2026-02-09';
const safety = { live_trading_enabled: false, broker_orders_enabled: false };

class Element {
  constructor(dataset = {}) {
    this.dataset = dataset;
    this.attributes = new Map();
    this.events = new Map();
    this.rows = [];
    this.children = [];
    this.value = '';
    this.textContent = '';
    this.hidden = false;
    this.classList = { toggle() {} };
    this.clientWidth = 400;
    this.clientHeight = 245;
  }

  replaceChildren() {
    this.children = [];
    this.rows = [];
  }

  append(node) {
    this.children.push(node);
  }

  addEventListener(name, callback) {
    this.events.set(name, callback);
  }

  setAttribute(name, value) {
    this.attributes.set(name, value);
  }

  removeAttribute(name) {
    this.attributes.delete(name);
  }

  querySelector(selector) {
    assert.equal(selector, 'tbody');
    this.body ??= new Element();
    return this.body;
  }

  insertRow() {
    const row = { cells: [], insertCell() {
      const cell = new Element();
      this.cells.push(cell);
      return cell;
    } };
    this.rows.push(row);
    return row;
  }

  getContext() {
    return null;
  }
}

function fixtureBrowser(source, hash = '', quoteSnapshot = null) {
  const ids = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(match => [match[1], new Element()]));
  ids.get('shared-market-data').textContent = JSON.stringify(quoteSnapshot);
  const accountLinks = ['top20', 'p4', 'c0'].map(account => new Element({ account }));
  const chartButtons = ['netReturn', 'nav', 'drawdown'].map(chart => new Element({ chart }));
  const requests = [];
  const window = new Element();
  window.location = { hash };

  const context = {
    window, AbortController, AbortSignal, setTimeout, clearTimeout, setInterval: () => {},
    document: {
      getElementById: id => ids.get(id),
      querySelectorAll: selector => selector === '[data-account]' ? accountLinks : chartButtons,
      createElement: () => new Element()
    },
    fetch: async (path, options) => {
      requests.push({ path, options });
      const result = await source(path, options);
      return new Response(JSON.stringify(result ?? {}), {
        status: result === undefined ? 503 : 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }
  };
  runInNewContext(script, context, { filename: 'dashboard.html' });

  return {
    requests, accountLinks, chartButtons,
    get: id => ids.get(id),
    text: id => ids.get(id).textContent,
    rows: id => ids.get(id).querySelector('tbody').rows,
    changeHash(value) {
      window.location.hash = value;
      window.events.get('hashchange')();
    }
  };
}

function top20() {
  return {
    status: {
      ...safety, schema_version: 'qtrade.top20-paper-status.v1', account_id: 'synthetic-top20',
      state: 'WAITING_REAL_CLOSE', observed_at: '2026-02-11T11:30:00+00:00',
      nav_cny: 1011020.50, net_profit_cny: 11020.50, net_return: 0.0110205,
      max_drawdown: -.015, cash_cny: 778000, fees_cny: 111, simulated_fills: 2,
      completed_sessions: 2, first_session: earlier, last_session: session, next_session: '2026-02-11',
      target_frozen: true, source_data_session: session, holdings: { SH600003: 500 },
      equity: [{ session: earlier, nav_cny: 985000 }, { session, nav_cny: 1011020.50 }]
    },
    report: {
      ...safety, schema_version: 'qtrade.paper-profitability.v1', account_id: 'synthetic-top20',
      state: 'RECONCILED', completed_sessions: 2, first_session: earlier, last_session: session,
      initial_cash_cny: '1000000', price_pnl_cny: '11131.50', excess_to_net_etf: '0.008',
      daily: [
        { session: earlier, state: 'RECONCILED', closing_nav_cny: '985000', net_pnl_cny: '-15000', fees_cny: '111' },
        {
          session, state: 'RECONCILED', observed_at: '2026-02-11T10:00:00+00:00', paper_status: 'PAPER_MARK_ONLY',
          closing_nav_cny: '1011020.50', net_pnl_cny: '26020.50', holding_price_pnl_cny: '26020.50', trade_price_pnl_cny: '0',
          fees_cny: '0', execution: { fill_count: 0, order_intent_count: 1, submitted_order_count: 0,
            target_vs_actual: [{ symbol: 'SH600003', desired_quantity: 600, actual_quantity: 500, difference_quantity: -100 }],
            blocked: { SH600003: 'TEST_COVERAGE_BLOCK' } },
          securities: [{ symbol: 'SH600003', opening_quantity: 500, closing_quantity: 500, holding_age_after_sessions: 2 }],
          coverage: { unknown_universe_count: 1, unknown_frozen_candidate_symbols: [], unknown_held_symbols: [] }
        }
      ],
      five_session_reviews: [{ first_session: earlier, last_session: session, sessions: 2, net_pnl_cny: '11020.50', fees_cny: '111' }],
      net_etf_benchmark: { state: 'OBSERVED_NET_BENCHMARK', net_return: '0.003', fees_cny: '6',
        contract: { instrument: 'SH510300', initial_cash_fraction: '0.8', lot_size: 100 },
        series: [{ state: 'OBSERVED', session, nav_cny: '1003000', net_return: '0.003' }] }
    }
  };
}

function personal() {
  return {
    ...safety, schema_version: 'qtrade.public-personal-paper.v1', mode: 'PAPER',
    accounts: {
      p4: {
        status: { ...safety, state: 'SESSION_COMPLETE', last_session: session, first_session: session, completed_sessions: 1 },
        profitability: { net_pnl_cny: '12.75', latest_nav_cny: '30012.75', net_return: '0.000425', fees_cny: '0',
          max_drawdown: '0', account_series: [{ session, nav_cny: '30012.75', opening_nav_cny: '30000', drawdown: '0', fees_cny: '0' }],
          net_etf_benchmark: null },
        holdings: [{ instrument: 'SZ000007', quantity: 100, market_value_cny: '200' }]
      },
      c0: {
        status: { ...safety, state: 'SETTLEMENT_REQUIRES_RECONCILIATION', valuation_uncertain: true, last_session: earlier, completed_sessions: 1 },
        profitability: { net_pnl_cny: null, latest_nav_cny: '29743.15', net_return: null, account_series: [], net_etf_benchmark: null },
        holdings: [{ instrument: 'SZ000008', quantity: 200, market_value_cny: '100' }]
      }
    }
  };
}

function demoBrowser(hash) {
  const { status, report } = top20();
  return fixtureBrowser(path => ({
    [statusPath]: status, [reportPath]: report, [personalPath]: personal()
  })[path], hash);
}

const tick = () => new Promise(resolve => setImmediate(resolve));

test('Top20 is the default and shows late valuation, benchmark, attribution and review from the two original reads', async () => {
  const page = demoBrowser('');
  await tick();
  assert.deepEqual(page.requests.map(row => row.path), [statusPath, reportPath]);
  for (const read of page.requests) assert.equal(read.options.method ?? 'GET', 'GET');
  assert.equal(page.text('nav'), '1,011,020.50');
  assert.equal(page.text('return'), '累计收益率 1.10%');
  assert.equal(page.text('net-benchmark'), '0.30%');
  assert.equal(page.text('benchmark-fees'), '6.00');
  assert.equal(page.text('net-excess'), '0.80 个百分点');
  assert.match(page.text('settlement-note'), /2026-02-10.*迟到行情/);
  assert.equal(page.get('chart').hidden, false);
  assert.equal(page.get('benchmark-key').hidden, false);
  assert.equal(page.rows('daily-attribution')[0].cells[7].textContent, '0.00');
  assert.equal(page.rows('reviews-table')[0].cells[1].textContent, '2 / 5 会话');
  assert.match(page.text('execution-summary'), /交易意图 1.*成交 0/);
  assert.match(page.text('coverage-summary'), /池内未知行情 1/);
  assert.equal(page.rows('execution-differences')[0].cells[4].textContent, 'TEST_COVERAGE_BLOCK');
  assert.equal(page.get('security-contribution').rows.length, 1);

  page.chartButtons[2].events.get('click')();
  assert.match(page.get('chart').attributes.get('aria-label'), /回撤/);
  assert.equal(page.get('benchmark-key').hidden, true);
});

test('P4 and C0 use one template and preserve missing benchmarking and uncertain valuations', async () => {
  const page = demoBrowser('#personal');
  await tick();
  assert.deepEqual(page.requests.map(row => row.path), [personalPath]);
  assert.equal(page.accountLinks[1].attributes.get('aria-current'), 'page');
  assert.equal(page.text('cash'), '—');
  assert.equal(page.text('fees'), '0.00');
  assert.equal(page.text('daily-pnl'), '+12.75');
  assert.equal(page.text('nav'), '30,012.75');
  assert.match(page.text('benchmark-state'), /待发布/);
  assert.equal(page.get('benchmark-key').hidden, true);
  assert.deepEqual(page.get('positions').rows[0].cells.map(cell => cell.textContent), ['SZ000007', '100', '200.00']);

  page.changeHash('#c0');
  assert.equal(page.text('nav'), '—', 'previous account clears on selection');
  await tick();
  assert.equal(page.accountLinks[2].attributes.get('aria-current'), 'page');
  assert.equal(page.text('nav-label'), '最近确认净值 / 元');
  assert.equal(page.text('nav'), '29,743.15');
  assert.match(page.text('nav-asof'), /当前估值待核对.*2026-02-09/);
  assert.match(page.text('state'), /结算暂停/);
  assert.equal(page.text('net-pnl'), '—');
  assert.deepEqual(page.get('positions').rows[0].cells.map(cell => cell.textContent), ['SZ000008', '200', '—']);
});

test('an out-of-date account response cannot overwrite the selected account view', async () => {
  const hold = [];
  const { status, report } = top20();
  const page = fixtureBrowser(path => path === personalPath ? personal()
    : new Promise(resolve => hold.push(() => resolve(path === statusPath ? status : report))));
  page.changeHash('#personal');
  await tick();
  assert.equal(page.text('nav'), '30,012.75');
  assert.equal(page.requests[0].options.signal.aborted, true);
  hold.forEach(release => release());
  await tick();
  assert.equal(page.text('nav'), '30,012.75');
  assert.equal(page.rows('reviews-table').length, 0);
});

test('a Top20 status/report settlement mismatch keeps the verified status and withholds mismatched detail', async () => {
  const { status, report } = top20();
  report.last_session = earlier;
  const page = fixtureBrowser(path => path === statusPath ? status : report, '#top20');
  await tick();
  assert.equal(page.text('nav'), '1,011,020.50');
  assert.equal(page.text('net-benchmark'), '—');
  assert.match(page.text('profitability-state'), /不同会话/);
  assert.equal(page.rows('reviews-table').length, 0);
  assert.equal(page.get('session-detail').hidden, true);
});

test('missing and non-PAPER documents fail closed without turning unknown numbers into zero', async () => {
  const { status } = top20();
  status.live_trading_enabled = true;
  const page = fixtureBrowser(path => path === statusPath ? status : undefined);
  await tick();
  assert.equal(page.text('nav'), '—');
  assert.equal(page.text('fees'), '—');
  assert.equal(page.text('net-pnl'), '—');
  assert.equal(page.get('chart').hidden, true);
  assert.match(page.text('holdings-empty'), /待核对/);
});

test('the personal projection must affirm PAPER authority', async () => {
  const snapshot = personal();
  snapshot.accounts.p4.status.broker_orders_enabled = true;
  const page = fixtureBrowser(() => snapshot, '#personal');
  await tick();
  assert.equal(page.text('nav'), '—');
  assert.equal(page.get('chart').hidden, true);
  assert.equal(page.get('positions').rows.length, 0);
});

test('navigation links to both market views and personal research', () => {
  assert.match(html, /href="\/" aria-label="QTrade 主入口"/);
  assert.match(html, /href="#market">行情/);
  assert.match(html, /href="\/#\/data">正式行情与更新记录/);
  assert.match(html, /href="\/research\/personal\/">个人研究/);
  assert.doesNotMatch(html, /@import|https?:\/\//);
});

test('shared close quotes stay visible while the formal publication is behind', async () => {
  const page = fixtureBrowser(() => ({
    current: { data_end: earlier, universe_count: 4422 },
    data_state: 'BEHIND_TARGET',
    health: { state: 'BLOCKED_PROVIDER_OR_TRANSPORT_STOP', expected_complete_day: session }
  }), '#market', {
    market_day: session, observed_at: '2026-02-11T09:52:47.000Z',
    rows: [
      ['sh.600001', '交易样例', 22, 24, 21, 23, 22, 984],
      ['sz.000001', '未知昨收', 12, 13, 11, 12.5, null, null]
    ]
  });
  await tick();
  assert.deepEqual(page.requests.map(row => row.path), ['/api/data-service']);
  assert.match(page.text('formal-market-status'), /2026-02-09.*2026-02-10.*供应商访问暂停/);
  assert.equal(page.text('shared-market-day'), '2026-02-10 收盘');
  assert.match(page.text('shared-market-status'), /17:52:47/);
  assert.equal(page.get('market-view').hidden, false);
  assert.equal(page.get('account-view').hidden, true);
  assert.equal(page.rows('market-quotes')[1].cells[6].textContent, '—');

  page.get('market-query').value = '600001';
  page.get('market-query').events.get('input')();
  assert.deepEqual(page.rows('market-quotes')[0].cells.map(cell => cell.textContent),
    ['sh.600001', '交易样例', '22.00', '24.00', '21.00', '23.00', '4.55%', '984']);
  assert.equal(page.rows('market-quotes').length, 1);
});
