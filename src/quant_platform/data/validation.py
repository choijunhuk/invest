"""데이터 검증기 — 이상한 데이터로 정직한 백테스트는 불가능하다.

탐지 항목: 음수/0 가격, high < low, OHLC 범위 위반, 중복 날짜,
결측치, 비정상 점프(하루 ±50% 초과 — 수정주가라면 분할 누락 신호).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ValidationResult:
    ticker: str
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def validate_ohlcv(df: pd.DataFrame, ticker: str = "?") -> ValidationResult:
    r = ValidationResult(ticker=ticker)
    price_cols = ["open", "high", "low", "close", "adj_close"]

    if df.index.duplicated().any():
        r.issues.append(f"중복 날짜 {int(df.index.duplicated().sum())}건")
    if not df.index.is_monotonic_increasing:
        r.issues.append("날짜가 오름차순이 아님")

    n_na = int(df[price_cols + ["volume"]].isna().sum().sum())
    if n_na:
        r.issues.append(f"결측치 {n_na}건")

    finite = df[price_cols].dropna()
    if (finite <= 0).any().any():
        r.issues.append("0 이하 가격 존재")
    if (df["high"] < df["low"]).any():
        r.issues.append(f"high < low {int((df['high'] < df['low']).sum())}건")
    bad_range = (df["close"] > df["high"]) | (df["close"] < df["low"])
    if bad_range.any():
        r.issues.append(f"close가 [low, high] 밖 {int(bad_range.sum())}건")
    if (df["volume"] < 0).any():
        r.issues.append("음수 거래량 존재")

    jumps = df["close"].pct_change(fill_method=None).abs()
    n_jumps = int((jumps > 0.5).sum())
    if n_jumps:
        r.issues.append(f"일일 ±50% 초과 점프 {n_jumps}건 (분할 미수정 의심)")

    return r


def validate_universe(frames: dict[str, pd.DataFrame]) -> list[ValidationResult]:
    return [validate_ohlcv(df, t) for t, df in frames.items()]
