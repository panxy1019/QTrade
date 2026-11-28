"""Revalue the most recently settled personal PAPER equity sleeve at a uniform shock."""

from datetime import date
from decimal import Decimal, InvalidOperation


def simulate(snapshot, request):
    if not isinstance(request, dict) or set(request) != {"account", "shock_percent"}:
        raise ValueError("需要选择个人账户及价格变动幅度")
    account = request["account"]
    percent = request["shock_percent"]
    if (
        account not in ("p4", "c0")
        or type(percent) is not int
        or not -100 <= percent <= 100
    ):
        raise ValueError("请选择有效账户，价格变动幅度须为 −100 至 100 的整数")
    try:
        book = snapshot["accounts"][account]
        day = date.fromisoformat(book["status"]["last_session"])
        pnl = book["profitability"]
        nav = Decimal(str(pnl["latest_nav_cny"]))
        stocks = Decimal(str(pnl["stock_market_value_cny"]))
        if not nav.is_finite() or nav <= 0 or not stocks.is_finite() or stocks < 0:
            raise InvalidOperation
    except (KeyError, TypeError, ValueError, InvalidOperation) as err:
        raise LookupError("缺少可核实的已结算净值或股票市值") from err
    change = stocks * percent / 100
    return {
        "study": "personal_holdings_price_shock",
        "state": "COMPLETED",
        "account": account,
        "session": day.isoformat(),
        "shock_percent": percent,
        "base_nav_cny": str(nav),
        "stock_market_value_cny": str(stocks),
        "scenario_pnl_cny": str(change),
        "scenario_nav_cny": str(nav + change),
        "scenario_return": str(change / nav),
    }
