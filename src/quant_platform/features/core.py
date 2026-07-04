"""기본 피처 함수들.

계약 (하드 제약 C-7): 모든 피처의 t 시점 값은 t 시점까지의 데이터만 사용한다.
이 계약은 features.leakage.assert_no_lookahead로 전 피처에 대해 자동 검증되며,
새 피처를 추가하면 반드시 FEATURE_REGISTRY에 등록해야 한다 — 등록만 하면
tests/test_leakage.py가 자동으로 새 피처도 검사한다.

모든 함수는 표준 OHLCV DataFrame(schema.py)을 받아 Series를 돌려준다.
계산은 수정주가(adj_close) 기준.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame], pd.Series]


def returns(df: pd.DataFrame, n: int = 1) -> pd.Series:
    return df["adj_close"].pct_change(n)


def sma(df: pd.DataFrame, n: int = 20) -> pd.Series:
    return df["adj_close"].rolling(n).mean()


def ema(df: pd.DataFrame, n: int = 20) -> pd.Series:
    return df["adj_close"].ewm(span=n, adjust=False).mean()


def rsi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder RSI. ewm(alpha=1/n)은 과거 방향 지수가중이라 lookahead가 없다."""
    delta = df["adj_close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = gain / loss  # loss=0이면 inf → RSI 100, 0/0이면 NaN → 중립 50
    out = 100 - 100 / (1 + rs)
    return out.where(~(gain.eq(0) & loss.eq(0)), 50.0)


def bollinger_pct_b(df: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    """%B: 밴드 내 상대 위치 (0=하단, 1=상단)."""
    mid = df["adj_close"].rolling(n).mean()
    std = df["adj_close"].rolling(n).std(ddof=0)
    upper, lower = mid + k * std, mid - k * std
    return (df["adj_close"] - lower) / (upper - lower)


def rolling_volatility(df: pd.DataFrame, n: int = 20) -> pd.Series:
    return df["adj_close"].pct_change().rolling(n).std()


def momentum(df: pd.DataFrame, n: int = 126) -> pd.Series:
    """시계열 모멘텀: 과거 n일 누적 수익률."""
    return df["adj_close"].pct_change(n)


def volume_zscore(df: pd.DataFrame, n: int = 20) -> pd.Series:
    v = df["volume"].astype(float)
    return (v - v.rolling(n).mean()) / v.rolling(n).std(ddof=0)


# 누수 테스트가 순회하는 레지스트리. 새 피처는 여기 등록할 것.
FEATURE_REGISTRY: dict[str, FeatureFn] = {
    "returns_1d": lambda df: returns(df, 1),
    "returns_5d": lambda df: returns(df, 5),
    "returns_20d": lambda df: returns(df, 20),
    "sma_20": lambda df: sma(df, 20),
    "sma_60": lambda df: sma(df, 60),
    "ema_20": lambda df: ema(df, 20),
    "rsi_14": lambda df: rsi(df, 14),
    "bollinger_pct_b": lambda df: bollinger_pct_b(df),
    "volatility_20d": lambda df: rolling_volatility(df, 20),
    "momentum_126d": lambda df: momentum(df, 126),
    "volume_zscore_20d": lambda df: volume_zscore(df, 20),
}
