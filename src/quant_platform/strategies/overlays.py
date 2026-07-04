"""전략 오버레이 — 기존 전략을 감싸 시그널을 변형하는 조합 계층.

오버레이도 Strategy 인터페이스를 그대로 구현하므로:
- 엔진/리스크/페이퍼 어디서든 일반 전략과 똑같이 동작한다 (코드 변경 0)
- no-lookahead 계약도 동일하게 적용되고 테스트된다
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_platform.features.core import rolling_volatility

TRADING_DAYS = 252


class VolatilityTargetOverlay:
    """변동성 타게팅: 시그널 크기를 목표 변동성 / 실현 변동성으로 조절.

    - 기반 전략이 1(롱)을 낼 때, 그 종목의 최근 실현 변동성이 목표(연 15% 등)
      보다 높으면 비중을 줄인다: weight = min(1, target / realized).
    - 레버리지 금지: 배율 상한 1.0 (변동성이 낮아도 비중을 늘리지 않는다 —
      총 노출 한도와 일관성 유지).
    - 실현 변동성은 rolling std(과거만 사용)라 lookahead 없음.
    """

    def __init__(self, base, vol_target_annual: float = 0.15,
                 vol_window: int = 20):
        self.base = base
        self.vol_target_annual = vol_target_annual
        self.vol_window = vol_window
        self.name = f"{base.name}+voltarget"

    def params(self) -> dict:
        return {**self.base.params(), "vol_target_annual": self.vol_target_annual,
                "vol_window": self.vol_window}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        sig = self.base.generate_signals(data)
        realized = rolling_volatility(data, self.vol_window) * np.sqrt(TRADING_DAYS)
        scale = (self.vol_target_annual / realized).clip(upper=1.0)
        # 변동성 미확정(warmup) 구간은 진입하지 않는 쪽이 보수적
        return (sig * scale).fillna(0.0)


class RegimeFilterOverlay:
    """레짐 필터: 벤치마크가 장기 이평선 아래면 위험자산 비중을 줄인다.

    - 벤치마크 수정종가 > SMA(ma_window)면 risk-on (배율 1.0),
      아니면 risk-off (배율 risk_off_scale, 기본 0.0 = 전량 현금).
    - 레짐은 t일 종가로 판정 → 체결은 t+1일 시가. 엔진의 체결 계약과
      동일하므로 lookahead 없음 (test_overlays.py가 검증).
    - 벤치마크 SMA warmup 구간과 벤치마크에 없는 날짜는 보수적으로
      risk-off 취급 (NaN 비교 → False).
    """

    def __init__(self, base, benchmark: pd.DataFrame, ma_window: int = 200,
                 risk_off_scale: float = 0.0):
        self.base = base
        self.ma_window = ma_window
        self.risk_off_scale = risk_off_scale
        px = benchmark["adj_close"]
        risk_on = px > px.rolling(ma_window).mean()
        self._scale = risk_on.astype(float) * (1.0 - risk_off_scale) + risk_off_scale
        self.name = f"{base.name}+regime"

    def params(self) -> dict:
        return {**self.base.params(), "regime_ma_window": self.ma_window,
                "risk_off_scale": self.risk_off_scale}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        sig = self.base.generate_signals(data)
        scale = self._scale.reindex(data.index).ffill().fillna(self.risk_off_scale)
        return sig * scale
