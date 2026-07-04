"""실행 계층 공통: 포트폴리오 원장 + 시뮬레이터 실행기.

하드 제약 B-5의 두 번째 방어선: 실행기는 ApprovedOrder 타입만 받는다.
(첫 번째 방어선은 ApprovedOrder 생성 자체가 RiskManager 밖에서 불가능하다는 것.)
백테스트와 페이퍼 트레이딩이 이 SimulatedExecutor를 공유한다 —
"같은 전략 코드, 같은 RiskManager, 같은 체결 로직"이라는 설계 원칙.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from quant_platform.backtest.costs import CostModel
from quant_platform.risk.manager import ApprovedOrder, Side
from quant_platform.utils.logging import get_logger

logger = get_logger()


@dataclass(frozen=True)
class Fill:
    ticker: str
    side: Side
    qty: float
    fill_price: float
    commission: float
    date: str


@dataclass
class Portfolio:
    """현금 + 포지션 원장. 평가액 계산과 체결 반영만 담당한다."""

    cash: float
    positions: dict[str, float] = field(default_factory=dict)
    cost_basis: dict[str, float] = field(default_factory=dict)  # 라운드트립 PnL용
    fills: list[Fill] = field(default_factory=list)
    round_trips: list[dict] = field(default_factory=list)

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(q * prices.get(t, 0.0)
                               for t, q in self.positions.items())

    def apply_fill(self, fill: Fill) -> None:
        qty = self.positions.get(fill.ticker, 0.0)
        if fill.side is Side.BUY:
            self.cash -= fill.fill_price * fill.qty + fill.commission
            self.cost_basis[fill.ticker] = (
                self.cost_basis.get(fill.ticker, 0.0)
                + fill.fill_price * fill.qty + fill.commission)
            self.positions[fill.ticker] = qty + fill.qty
        else:
            proceeds = fill.fill_price * fill.qty - fill.commission
            self.cash += proceeds
            basis = self.cost_basis.get(fill.ticker, 0.0)
            sold_basis = basis * (fill.qty / qty) if qty else 0.0
            self.cost_basis[fill.ticker] = basis - sold_basis
            self.positions[fill.ticker] = qty - fill.qty
            if abs(self.positions[fill.ticker]) < 1e-9:
                # 포지션 완전 청산 → 라운드트립 확정
                self.round_trips.append({"ticker": fill.ticker, "exit_date": fill.date,
                                         "pnl": proceeds - sold_basis})
                self.positions.pop(fill.ticker)
                self.cost_basis.pop(fill.ticker, None)
        self.fills.append(fill)


class SimulatedExecutor:
    """승인된 주문을 시장가(+비용 모델)로 체결하는 시뮬레이터."""

    def __init__(self, cost_model: CostModel):
        self.cost_model = cost_model

    def execute(self, approved: ApprovedOrder, market_price: float,
                portfolio: Portfolio) -> Fill:
        if not isinstance(approved, ApprovedOrder):
            raise TypeError(
                "실행기는 ApprovedOrder만 받습니다. RiskManager.approve()를 "
                "거치지 않은 주문은 체결할 수 없습니다 (하드 제약 B-5)."
            )
        o = approved.order
        price = self.cost_model.fill_price(market_price, o.side)
        fee = self.cost_model.commission(price, o.qty)
        fill = Fill(ticker=o.ticker, side=o.side, qty=o.qty,
                    fill_price=price, commission=fee, date=o.date)
        portfolio.apply_fill(fill)
        return fill
