"""Restore declared RAW cent prices from pinned originals, never by guessing.

The provider remains its original Float32 projection. Only a separately bound
personal RAW execution view can recover the original price and exact notional.
Unknown/off-tick originals or a different native projection are rejected.
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from .contract import digest
from .fees import FeeSchedule, require
from .preparation import frame_pin

PRICE_FIELDS = ('$open', '$high', '$low', '$close')
SCHEMA = 'qtrade.personal-source-raw-cent-prices.v1'


def source_raw_price_shard(rows: list[dict[str, Any]], calendar: list[str], days: list[str]) -> Any:
    """Keep all provider constraints, restoring only original OHLC price values."""
    import numpy as np
    import pandas as pd
    from .source_controls import raw_quote_shard

    require(days == sorted(set(days)) and set(days) <= set(calendar), 'SOURCE_RAW_PRICE_DAYS')
    projected = raw_quote_shard(rows, calendar).loc[pd.to_datetime(days)].rename_axis('datetime').copy()
    offsets = {day: index for index, day in enumerate(calendar)}
    available = projected['$open'].notna().to_numpy()
    for field in PRICE_FIELDS:
        values = np.array([rows[offsets[day]].get(field[1:]) for day in days], dtype='float64')
        values = np.where(available, values, np.nan)
        finite = values[available]
        require(np.isfinite(finite).all() and (finite > 0).all() and
                np.array_equal(finite, np.round(finite, 2)), 'SOURCE_RAW_PRICE_NOT_CENT')
        require(np.array_equal(values.astype('float32').astype('float64'), projected[field].to_numpy(), equal_nan=True),
                'SOURCE_RAW_PRICE_PROVIDER_PROJECTION')
        projected[field] = values
    return projected


class OriginalRawPriceView:
    def __init__(self, source: Any, provider_quotes: Any, days: list[str]):
        import numpy as np
        import pandas as pd
        from .source_controls import FixedSourceControls

        require(type(source) is FixedSourceControls, 'SOURCE_RAW_PRICE_FIXED_READER')
        source.verify_unchanged()
        self.source = source
        self.days = list(days)
        self._provider = provider_quotes.copy(deep=True)
        parts = []
        for code in source.instruments:
            shard = source_raw_price_shard(source.read_symbol(code), source.calendar, self.days)
            expected = shard.copy()
            expected[list(PRICE_FIELDS)] = expected[list(PRICE_FIELDS)].astype('float32').astype('float64')
            observed = provider_quotes.xs(code, level='instrument')
            require(observed.index.equals(expected.index) and set(observed.columns) == set(expected.columns) and
                    np.array_equal(observed[expected.columns].to_numpy(), expected.to_numpy(), equal_nan=True),
                    'SOURCE_RAW_PRICE_BOUND_PROVIDER')
            parts.append(shard)
        self._quotes = pd.concat(parts, keys=source.instruments, names=['instrument'])
        require(self._quotes.index.equals(provider_quotes.index) and
                (self._quotes['$factor'].dropna() == 1).all(), 'SOURCE_RAW_PRICE_RAW_FACTOR_ONE')
        self._provider_hash = frame_pin(self._provider)
        self._raw_hash = frame_pin(self._quotes)
        self._source_id = source.identity
        source.verify_unchanged()
        self.identity = digest(self.descriptor())
        self._raw_share_sessions: list[dict[str, Any]] = []

    def descriptor(self) -> dict[str, Any]:
        return dict(schema_version=SCHEMA, source_controls_id=self._source_id,
            source_root=str(self.source.root), source_pins_id=digest(self.source.pins),
            instruments=self.source.instruments, quote_days=self.days,
            provider_quote_values_sha256=self._provider_hash, execution_quote_values_sha256=self._raw_hash,
            restored_fields=list(PRICE_FIELDS), price_unit_cny='0.01',
            native_projection='EXACT_FLOAT32_ROUNDTRIP_OF_BOUND_ORIGINAL',
            native_bar_scope='ONE_OBSERVED_SOURCE_SESSION_NO_FUTURE_PRICE_FILL',
            native_share_snapshot_mapping='EXISTING_INTEGER_RAW_MAPPING_MUST_MATCH_EXECUTED_FIFO',
            off_tick_or_unknown_original_not_rounded=True, provider_or_original_files_modified=False,
            legacy_hfq_policy_changed=False, live_trading_enabled=False)

    def quotes(self) -> Any:
        return self._quotes.copy(deep=True)

    def restore(self, code: str, start: Any, end: Any, field: str, native_value: Any) -> Any:
        import math
        import pandas as pd

        first, last = pd.Timestamp(start), pd.Timestamp(end)
        day = first.normalize()
        require(field in PRICE_FIELDS and last >= first and str(day.date()) in self.source.offsets,
                'SOURCE_RAW_PRICE_SINGLE_SESSION_FIELD')
        offset = self.source.offsets[str(day.date())]
        # A native Friday daily bar may include the weekend. At the terminal
        # source date the provider's calendar tail has no additional observed
        # quote. Do not invent that next session as calendar-day + 1.
        if offset+1 < len(self.source.calendar):
            require(last < pd.Timestamp(self.source.calendar[offset+1]), 'SOURCE_RAW_PRICE_SINGLE_SESSION_FIELD')
        key = (code, day)
        require(key in self._quotes.index, 'SOURCE_RAW_PRICE_SCOPE')
        expected = float(self._provider.loc[key, field])
        native = math.nan if native_value is None else float(native_value)
        require((math.isnan(expected) and math.isnan(native)) or native == expected,
                'SOURCE_RAW_PRICE_NATIVE_PROJECTION_CONFLICT')
        return native_value if math.isnan(expected) else float(self._quotes.loc[key, field])

    def notional(self, code: str, start: Any, raw_shares: int, *, field: str = '$open') -> Decimal:
        import pandas as pd
        require(type(raw_shares) is int and raw_shares > 0 and field in {'$open','$close'},
                'SOURCE_RAW_PRICE_INTEGER_QUANTITY')
        price = Decimal(str(self._quotes.loc[(code, pd.Timestamp(start).normalize()), field]))
        require(price.is_finite() and price > 0 and price == price.quantize(Decimal('.01')), 'SOURCE_RAW_PRICE_NOTIONAL')
        return price * raw_shares

    def affordable(self, code: str, start: Any, *, raw_limit: int, cash_limit: float,
                   fees: FeeSchedule, fee_session: str, field: str = '$open') -> int:
        """Clip with the very same bound notional as planning and settlement."""
        import math
        require(type(raw_limit) is int and raw_limit >= 0 and math.isfinite(cash_limit) and cash_limit >= 0,
                'SOURCE_RAW_PRICE_BUY_SOLVER_INPUT')
        low, high = 0, raw_limit//100
        while low < high:
            middle = (low+high+1)//2
            value = self.notional(code,start,middle*100,field=field)
            fee = fees.calculate(value,1,fee_session)['total']
            fits = (value+fee <= Decimal(str(cash_limit)) and
                    cash_limit-(float(value)+float(fee)) >= 0)
            if fits:low=middle
            else:high=middle-1
        return low*100

    def canonical_holdings(self, session: str, native_holdings: dict[str, float],
                           fifo_raw_holdings: dict[str, int]) -> dict[str, int]:
        """Map native working floats to already executed integer RAW quantities.

        Native Position derives amount as value/price. Keep that engine state;
        use the existing guarded RAW conversion and require exact FIFO agreement
        at the receipt boundary, just as the native action bridge already does.
        """
        from .exchange import integer_raw_shares
        require(session in self.days and
                (not self._raw_share_sessions or session > self._raw_share_sessions[-1]['session']) and
                set(native_holdings) == set(fifo_raw_holdings) and
                all(type(q) is int and q > 0 for q in fifo_raw_holdings.values()),
                'SOURCE_RAW_SHARE_MAPPING_SCOPE')
        native = {code: float(qty) for code,qty in native_holdings.items()}
        raw = {code: integer_raw_shares(qty,1.0) for code,qty in native.items()}
        require(raw == fifo_raw_holdings, 'SOURCE_RAW_SHARE_FIFO_CONFLICT')
        self._raw_share_sessions.append(dict(session=session,native_holdings=native,
            raw_holdings=dict(raw),fifo_raw_holdings=dict(fifo_raw_holdings)))
        return dict(raw)

    def share_mapping_receipt(self, completed: list[str]) -> dict[str, Any]:
        from copy import deepcopy
        selected = deepcopy([row for row in self._raw_share_sessions if row['session'] in set(completed)])
        require([row['session'] for row in selected] == completed, 'SOURCE_RAW_SHARE_MAPPING_GRID')
        body = dict(schema_version='qtrade.personal-source-raw-share-mapping.v1',
            source_controls_id=self._source_id,price_precision_id=self.identity,
            mapping_function='qtrade.research.personal.exchange.integer_raw_shares',
            source_sha256=self.source_sha256(),native_position_amounts_modified=False,
            native_completed_closes_only=True,sessions=selected,live_trading_enabled=False)
        return {**body,'raw_share_mapping_id':digest(body)}

    def verify_unchanged(self, execution_quotes: Any) -> None:
        require(self.source.identity == self._source_id and self.identity == digest(self.descriptor()) and
                frame_pin(self._provider) == self._provider_hash and frame_pin(self._quotes) == self._raw_hash and
                frame_pin(execution_quotes) == self._raw_hash, 'SOURCE_RAW_PRICE_VIEW_CHANGED')
        self.source.verify_unchanged()

    def source_sha256(self) -> dict[str, str]:
        from qtrade.research.data_versions import file_hash
        root = Path(__file__).resolve().parents[4]
        name = 'src/qtrade/research/personal/raw_price_precision.py'
        return {name: file_hash(root/name)}
