"""거래 비용 모델 (하드 제약 C-8: 비용 없는 백테스트 금지).

체결 가정 (문서화 의무):
- 시그널은 t일 종가 데이터로 계산되고, 체결은 t+1일 시가에서 일어난다.
- 슬리피지: 매수는 시가보다 slippage_bps만큼 비싸게, 매도는 싸게 체결된다.
- 수수료: 체결 명목가액 × commission_bps.
- 미국 주식이므로 거래세는 없다 (SEC fee 등 미세 비용은 슬리피지에 포함 간주).
"""

from __future__ import annotations

from dataclasses import dataclass

from quant_platform.risk.manager import Side


@dataclass(frozen=True)
class CostModel:
    commission_bps: float
    slippage_bps: float

    def fill_price(self, market_price: float, side: Side) -> float:
        slip = self.slippage_bps / 10_000
        return market_price * (1 + slip) if side is Side.BUY else market_price * (1 - slip)

    def commission(self, fill_price: float, qty: float) -> float:
        return fill_price * qty * (self.commission_bps / 10_000)

    @property
    def is_costless(self) -> bool:
        return self.commission_bps == 0 and self.slippage_bps == 0
