"""테스트 공용 픽스처.

테스트는 네트워크 없이 돌아야 하므로 합성 OHLCV 데이터를 쓴다.
합성 데이터는 시드 고정 기하 브라운 운동 + 규칙 기반 OHLC로,
'같은 시드 → 같은 데이터'가 보장된다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_platform.data.schema import MarketData, normalize_ohlcv


def make_ohlcv(n: int = 600, seed: int = 42, start_price: float = 100.0,
               drift: float = 0.0003, vol: float = 0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rets = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    volume = rng.integers(1_000_000, 5_000_000, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "adj_close": close, "volume": volume}, index=dates)
    return normalize_ohlcv(df)


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def market() -> MarketData:
    return MarketData({f"TICK{i}": make_ohlcv(seed=100 + i) for i in range(4)})
