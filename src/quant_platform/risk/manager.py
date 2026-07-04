"""RiskManager — 모든 주문의 유일한 관문 (하드 제약 B).

아키텍처 수준 강제:
- 실행기(백테스트/페이퍼/브로커 어댑터)는 ApprovedOrder 타입만 받는다.
- ApprovedOrder는 이 모듈의 비공개 토큰 없이는 생성이 불가능하다.
  RiskManager.approve()만 토큰을 알고 있으므로, "리스크 검사를 통과하지
  않은 주문이 실행기에 도달하는" 코드 경로는 타입/런타임 양쪽에서 막힌다.
  (tests/test_risk_bypass.py가 이를 증명한다 — 테스트 계획 2번)

검사 항목 (하드 제약 B-6):
  1. fat-finger: 수량/가격 유효성, 직전 종가 대비 가격 이탈, 주문 명목가액 상한
  2. 종목당 최대 비중
  3. 총 노출 한도
  4. 일일 손실 한도 (초과 시 신규 매수 차단, 청산은 허용)
  5. MDD 서킷 브레이커 (초과 시 신규 매수 차단, 청산은 허용)
거부된 주문은 사유와 함께 구조화 로그에 남는다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from quant_platform.utils.config import RiskConfig
from quant_platform.utils.logging import get_logger

logger = get_logger()

# ApprovedOrder 생성 토큰. 모듈 밖에서 이 객체를 참조하지 말 것 —
# 이름 그대로 "우회하면 안 되는" 비공개 구현 세부다.
_APPROVAL_TOKEN = object()


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Order:
    """전략/엔진이 만드는 '요청' 주문. 실행기는 이 타입을 받지 않는다."""

    ticker: str
    side: Side
    qty: float                # 주식 수 (양수)
    ref_price: float          # 주문 시점 기준가 (직전 종가 등, 검증용)
    date: str                 # 주문 발생일 (감사 로그용)


@dataclass(frozen=True)
class ApprovedOrder:
    """RiskManager.approve()만 발급할 수 있는 승인 주문."""

    order: Order
    checks_passed: tuple[str, ...]
    _token: object = field(repr=False, compare=False, default=None)

    def __post_init__(self):
        if self._token is not _APPROVAL_TOKEN:
            raise PermissionError(
                "ApprovedOrder는 RiskManager.approve()를 통해서만 생성할 수 "
                "있습니다. 리스크 검사를 우회하려는 코드 경로입니다."
            )


@dataclass(frozen=True)
class RiskDecision:
    approved: ApprovedOrder | None
    rejection_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.approved is not None


@dataclass
class PortfolioState:
    """리스크 검사에 필요한 계좌 스냅샷. 실행 계층이 매 주문 전에 채워준다."""

    cash: float
    positions: dict[str, float]        # ticker -> qty
    last_prices: dict[str, float]      # ticker -> 직전 종가
    equity: float                      # cash + 포지션 평가액
    peak_equity: float                 # 역대 최고 equity (MDD 계산용)
    day_start_equity: float            # 당일 시작 equity (일일 손실 계산용)


class RiskManager:
    def __init__(self, config: RiskConfig):
        self.config = config

    def approve(self, order: Order, state: PortfolioState) -> RiskDecision:
        reason = self._check(order, state)
        if reason is not None:
            logger.warning("주문 거부", ticker=order.ticker, side=order.side.value,
                           qty=order.qty, ref_price=order.ref_price,
                           date=order.date, reason=reason)
            return RiskDecision(approved=None, rejection_reason=reason)

        approved = ApprovedOrder(order=order,
                                 checks_passed=("fat_finger", "position_weight",
                                                "gross_exposure", "daily_loss",
                                                "mdd_circuit_breaker"),
                                 _token=_APPROVAL_TOKEN)
        logger.debug("주문 승인", ticker=order.ticker, side=order.side.value,
                     qty=order.qty, date=order.date)
        return RiskDecision(approved=approved)

    # ---- 개별 검사 -------------------------------------------------
    def _check(self, order: Order, s: PortfolioState) -> str | None:
        c = self.config

        # 1) fat-finger: 값 자체의 유효성
        if not (math.isfinite(order.qty) and order.qty > 0):
            return f"비정상 수량: {order.qty}"
        if not (math.isfinite(order.ref_price) and order.ref_price > 0):
            return f"비정상 가격: {order.ref_price}"
        last = s.last_prices.get(order.ticker)
        if last and abs(order.ref_price / last - 1) > c.max_price_deviation_pct:
            return (f"가격 이탈: 기준가 {order.ref_price:.2f}가 직전 종가 "
                    f"{last:.2f} 대비 ±{c.max_price_deviation_pct:.0%} 초과")
        notional = order.qty * order.ref_price
        if notional > c.max_order_equity_pct * s.equity:
            return (f"주문 명목가액 {notional:,.0f}이 equity의 "
                    f"{c.max_order_equity_pct:.0%} 초과 (fat-finger 의심)")

        is_sell_reducing = (order.side is Side.SELL
                            and s.positions.get(order.ticker, 0.0) > 0)

        # 청산(보유 축소) 주문은 아래의 노출/손실 제한을 적용하지 않는다 —
        # 위험을 줄이는 주문까지 막으면 서킷 브레이커에서 빠져나올 수 없다.
        if is_sell_reducing:
            return None

        # 2) 종목당 최대 비중 (매수 후 기준)
        cur_qty = s.positions.get(order.ticker, 0.0)
        new_value = (cur_qty + order.qty) * order.ref_price
        if new_value > c.max_position_weight * s.equity + 1e-9:
            return (f"종목 비중 초과: {order.ticker} 매수 후 "
                    f"{new_value / s.equity:.1%} > 한도 {c.max_position_weight:.0%}")

        # 3) 총 노출 한도 (매수 후 기준)
        gross = sum(qty * s.last_prices.get(t, 0.0)
                    for t, qty in s.positions.items())
        if gross + notional > c.max_gross_exposure * s.equity + 1e-9:
            return (f"총 노출 초과: {(gross + notional) / s.equity:.1%} > "
                    f"한도 {c.max_gross_exposure:.0%}")

        # 4) 일일 손실 한도
        if s.day_start_equity > 0:
            day_pnl = s.equity / s.day_start_equity - 1
            if day_pnl < -c.daily_loss_limit_pct:
                return (f"일일 손실 한도 발동: 당일 {day_pnl:.2%} < "
                        f"-{c.daily_loss_limit_pct:.0%}, 신규 매수 차단")

        # 5) MDD 서킷 브레이커
        if s.peak_equity > 0:
            dd = s.equity / s.peak_equity - 1
            if dd < -c.mdd_circuit_breaker_pct:
                return (f"MDD 서킷 브레이커 발동: 낙폭 {dd:.2%} < "
                        f"-{c.mdd_circuit_breaker_pct:.0%}, 신규 매수 차단")

        return None
