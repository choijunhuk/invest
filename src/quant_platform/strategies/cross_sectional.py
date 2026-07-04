"""횡단면(cross-sectional) 모멘텀 — 유니버스 내 상대 순위 상위 K 종목 보유.

시계열 모멘텀("내가 올랐나")과 달리 횡단면 모멘텀은 "남들보다 올랐나"를
본다. 하락장에서도 상대적 승자를 골라 항상 K종목을 보유하므로 시장 노출이
일정하다 — 절대 방어는 레짐/변동성 오버레이와 조합할 것.

인터페이스: 유니버스 전체를 봐야 하므로 per-ticker generate_signals 대신
generate_signal_panel(market) -> DataFrame(date × ticker)을 구현한다.
엔진이 hasattr로 감지해 사용한다 (백테스트 전용 — 페이퍼 트레이딩 경로는
아직 per-ticker 전략만 지원).

no-lookahead: t일 시그널은 t일까지의 수정종가 수익률 순위만 사용
(tests/test_cross_sectional.py가 절단 불변성으로 검증).
"""

from __future__ import annotations

import pandas as pd

from quant_platform.data.schema import MarketData


class CrossSectionalMomentum:
    name = "xs_momentum"

    def __init__(self, lookback: int = 126, top_k: int = 5):
        assert top_k >= 1, "top_k는 1 이상"
        self.lookback = lookback
        self.top_k = top_k

    def params(self) -> dict:
        return {"lookback": self.lookback, "top_k": self.top_k}

    def generate_signal_panel(self, market: MarketData) -> pd.DataFrame:
        px = pd.DataFrame({t: market.frames[t]["adj_close"]
                           for t in market.tickers})
        mom = px.pct_change(self.lookback)
        # method="first": 동률이면 티커 순서로 결정 — 결정론 유지
        rank = mom.rank(axis=1, ascending=False, method="first")
        # 엔진 사이징이 target/n_universe이므로 n/k를 곱해 선택 종목당
        # 1/k 비중이 되게 한다 (k=5, 유니버스 10 → 종목당 20%, 총 100%).
        scale = px.shape[1] / self.top_k
        sig = (rank <= self.top_k).astype(float) * scale
        # 모멘텀 미확정(warmup/결측) 종목은 진입하지 않는다
        return sig.where(mom.notna(), 0.0)
