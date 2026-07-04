"""Baseline 전략 5종 (Phase 1).

ML보다 baseline이 먼저다. 이 다섯이 모든 이후 실험의 비교 기준선이 된다.
모든 전략은 롱(1)/현금(0) 시그널을 낸다. 숏은 config의 allow_short가
true일 때만 엔진이 -1을 허용한다 (기본 false).

상태 전이(진입 후 청산까지 보유)가 필요한 전략은 ffill 패턴을 쓴다:
진입일에 1, 청산일에 0을 찍고 그 사이는 NaN → ffill. 이 방식은 벡터화돼
있으면서도 t 시점 값이 과거 이벤트에만 의존하므로 lookahead가 없다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_platform.features import core as F


class BuyAndHold:
    """모든 비교의 벤치마크. 첫날부터 끝까지 보유."""

    name = "buy_and_hold"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=data.index)

    def params(self) -> dict:
        return {}


class MACrossover:
    """이동평균 크로스오버: 단기 SMA > 장기 SMA면 롱, 아니면 현금."""

    name = "ma_crossover"

    def __init__(self, fast: int = 20, slow: int = 60):
        assert fast < slow, "fast는 slow보다 짧아야 한다"
        self.fast, self.slow = fast, slow

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        fast = F.sma(data, self.fast)
        slow = F.sma(data, self.slow)
        sig = (fast > slow).astype(float)
        # warm-up 구간(slow 미확정)은 포지션 없음
        sig[slow.isna()] = 0.0
        return sig

    def params(self) -> dict:
        return {"fast": self.fast, "slow": self.slow}


class RSIMeanReversion:
    """RSI 평균회귀: 과매도(<oversold)에 진입, 중립선(>exit_level) 회복 시 청산."""

    name = "rsi_mean_reversion"

    def __init__(self, period: int = 14, oversold: float = 30.0,
                 exit_level: float = 55.0):
        self.period, self.oversold, self.exit_level = period, oversold, exit_level

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        r = F.rsi(data, self.period)
        sig = pd.Series(np.nan, index=data.index)
        sig[r < self.oversold] = 1.0
        sig[r > self.exit_level] = 0.0
        return sig.ffill().fillna(0.0)

    def params(self) -> dict:
        return {"period": self.period, "oversold": self.oversold,
                "exit_level": self.exit_level}


class BollingerMeanReversion:
    """볼린저 밴드 평균회귀: 하단 이탈 시 진입, 중심선 회복 시 청산."""

    name = "bollinger"

    def __init__(self, period: int = 20, k: float = 2.0):
        self.period, self.k = period, k

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        pct_b = F.bollinger_pct_b(data, self.period, self.k)
        sig = pd.Series(np.nan, index=data.index)
        sig[pct_b < 0.0] = 1.0   # 하단 밴드 아래
        sig[pct_b > 0.5] = 0.0   # 중심선 위
        return sig.ffill().fillna(0.0)

    def params(self) -> dict:
        return {"period": self.period, "k": self.k}


class TimeSeriesMomentum:
    """시계열 모멘텀: 과거 lookback 수익률이 양(+)이면 롱, 아니면 현금."""

    name = "ts_momentum"

    def __init__(self, lookback: int = 126):
        self.lookback = lookback

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        mom = F.momentum(data, self.lookback)
        sig = (mom > 0).astype(float)
        sig[mom.isna()] = 0.0
        return sig

    def params(self) -> dict:
        return {"lookback": self.lookback}


def default_baselines() -> list:
    """Phase 1 비교 대상 5종 (기본 파라미터)."""
    return [BuyAndHold(), MACrossover(), RSIMeanReversion(),
            BollingerMeanReversion(), TimeSeriesMomentum()]
