"""표준 OHLCV 스키마.

모든 데이터 소스는 이 형태로 정규화된다:
- index: DatetimeIndex (naive, 거래소 로컬 날짜, 오름차순, 중복 없음)
- columns: open, high, low, close, adj_close, volume

수정주가 정책 (docs/DATA_LIMITATIONS.md에도 기록):
- yfinance를 auto_adjust=True로 받아 OHLC 전체가 배당/분할 수정가다.
- 따라서 adj_close == close. 컬럼을 굳이 남겨두는 이유는 스키마를
  소스에 독립적으로 유지하기 위해서다 (수정 전 가격을 주는 소스가 오면
  adj_close만 다른 값이 된다).
- 시그널 계산과 체결 시뮬레이션 모두 수정가 기준. 원시 가격과 수정가를
  섞어 쓰는 것이 백테스트 버그의 단골 원인이라 하나로 통일했다.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """소스별 DataFrame을 표준 스키마로 정규화한다."""
    out = df.copy()
    out.columns = [str(c).lower().replace(" ", "_") for c in out.columns]
    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    out = out[OHLCV_COLUMNS]
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out[~out.index.duplicated(keep="first")].sort_index()
    out.index.name = "date"
    return out.astype({c: "float64" for c in OHLCV_COLUMNS[:-1]} | {"volume": "int64"})


@dataclass
class MarketData:
    """유니버스 전체의 정렬된 시장 데이터.

    frames: ticker -> 표준 OHLCV DataFrame
    엔진이 쓰기 편하도록 (date × ticker) 패널로 꺼내는 헬퍼를 제공한다.
    날짜축은 교집합(모든 종목이 거래된 날)으로 정렬한다 — 대형주 유니버스라
    손실이 거의 없고, 결측 처리로 인한 미묘한 편향을 피한다.
    """

    frames: dict[str, pd.DataFrame]

    def __post_init__(self) -> None:
        common = None
        for df in self.frames.values():
            idx = df.index
            common = idx if common is None else common.intersection(idx)
        self.dates = common.sort_values() if common is not None else pd.DatetimeIndex([])
        self.frames = {t: df.loc[self.dates] for t, df in self.frames.items()}

    @property
    def tickers(self) -> list[str]:
        return list(self.frames.keys())

    def window(self, start, end) -> "MarketData":
        """[start, end] 구간의 부분 MarketData (walk-forward 분할용)."""
        return MarketData({t: df.loc[start:end] for t, df in self.frames.items()})

    def panel(self, field: str) -> pd.DataFrame:
        """field(open/close 등)를 (date × ticker) DataFrame으로 반환."""
        return pd.DataFrame({t: df[field] for t, df in self.frames.items()},
                            index=self.dates)
