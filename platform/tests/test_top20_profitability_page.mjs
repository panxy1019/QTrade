import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import vm from 'node:vm';

class Element {
  constructor() {
    this.hidden = false;
    this.textContent = '';
    this.value = '';
    this.rows = [];
    this.cells = [];
    this.children = [];
    this.listeners = {};
    this.nested = new Map();
  }
  querySelector(selector) {
    if (!this.nested.has(selector)) this.nested.set(selector, new Element());
    return this.nested.get(selector);
  }
  replaceChildren() {
    this.rows = [];
    this.children = [];
    this.value = '';
  }
  append(child) {
    this.children.push(child);
    if (!this.value) this.value = child.value;
  }
  insertRow() {
    const row = new Element();
    this.rows.push(row);
    return row;
  }
  insertCell() {
    const cell = new Element();
    this.cells.push(cell);
    return cell;
  }
  addEventListener(event, listener) {
    this.listeners[event] = listener;
  }
}

function page() {
  const elements = new Map();
  const element = selector => {
    if (!elements.has(selector)) elements.set(selector, new Element());
    return elements.get(selector);
  };
  const document = {querySelector: element, getElementById: id => element('#' + id), createElement: () => new Element()};
  const html = readFileSync(new URL('../web/top20-paper.html', import.meta.url), 'utf8');
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const start = script.lastIndexOf('\n    refresh();');
  assert.ok(start > 0);
  const context = vm.createContext({document, fetch: async () => {throw new Error('fixture unavailable');}});
  vm.runInContext(script.slice(0, start), context);
  return {element, context};
}

function day(session, changes = {}) {
  return {
    session,
    execution: {order_intent_count: 1, submitted_order_count: 1, fill_count: 1,
      rejected_order_count: 0, unfilled_or_partial_order_count: 0,
      target_vs_actual: [], blocked: {}},
    cohort_net_pnl_cny: {NEW_ENTRY: '1960', RETAINED: '0'},
    securities: [{symbol: 'SH600000', opening_quantity: 0, closing_quantity: 1000,
      holding_age_before_sessions: 0, holding_age_after_sessions: 1,
      holding_price_pnl_cny: '0', trade_price_pnl_cny: '2000', fees_cny: '40', net_pnl_cny: '1960'}],
    coverage: {unknown_universe_count: 1, unknown_frozen_candidate_symbols: [], unknown_held_symbols: []},
    ...changes,
  };
}

test('empty account has no session detail or five-session observation', () => {
  const {element, context} = page();
  context.renderAttributionDetails({daily: [], five_session_reviews: []});
  assert.equal(element('#session-detail').hidden, true);
  assert.equal(element('#attribution-session').children.length, 0);
  assert.equal(element('#five-session-review').textContent, '');
});

test('latest session opens first and the selected earlier session survives refresh', () => {
  const {element, context} = page();
  const report = {daily: [day('2026-11-17'), day('2026-11-18')],
    five_session_reviews: [{first_session: '2026-11-17', last_session: '2026-11-18', sessions: 2,
      net_pnl_cny: '2960', fees_cny: '40'}]};
  context.renderAttributionDetails(report);
  const selector = element('#attribution-session');
  assert.equal(selector.value, '2026-11-18');
  assert.equal(element('#session-detail').hidden, false);
  assert.match(element('#five-session-review').textContent, /2\/5 会话/);
  selector.value = '2026-11-17';
  selector.listeners.change();
  assert.deepEqual(element('#security-contribution').rows[0].cells.map(cell => cell.textContent),
    ['SH600000', '0', '1,000', '1', '0.00', '2,000.00', '40.00', '1,960.00']);
  context.renderAttributionDetails(report);
  assert.equal(selector.value, '2026-11-17');
  assert.match(element('#execution-summary').textContent, /成交 1 笔/);
});

test('unknown contribution stays missing and blocked quantities retain known values', () => {
  const {element, context} = page();
  const observation = day('2026-11-18');
  Object.assign(observation.securities[0], {opening_quantity: 1000, closing_quantity: 0,
    holding_age_before_sessions: 2, holding_age_after_sessions: null, net_pnl_cny: null});
  observation.execution.target_vs_actual = [{symbol: 'SH600000', desired_quantity: 0,
    actual_quantity: 0, difference_quantity: 0}];
  observation.execution.blocked = {SH600000: 'UNKNOWN_PRICE', SH600001: 'UNKNOWN_UNSELECTED_POOL_PRICE'};
  context.renderAttributionDetails({daily: [observation]});
  const stock = element('#security-contribution').rows[0].cells.map(cell => cell.textContent);
  assert.equal(stock[3], '2（已退出）');
  assert.equal(stock[7], '—');
  const differences = element('#execution-differences');
  assert.equal(differences.hidden, false);
  assert.equal(differences.querySelector('tbody').rows.length, 1);
  assert.deepEqual(differences.querySelector('tbody').rows[0].cells.map(cell => cell.textContent),
    ['SH600000', '0', '0', '0', 'UNKNOWN_PRICE']);
});

test('failed report refresh hides the previously displayed details', async () => {
  const {element, context} = page();
  context.renderAttributionDetails({daily: [day('2026-11-17')]});
  await context.refreshProfitability();
  assert.equal(element('#session-detail').hidden, true);
  assert.equal(element('#daily-attribution').hidden, true);
  assert.equal(element('#five-session-review').textContent, '');
});
