"""테스트 계획 2번: RiskManager 우회 불가 (하드 제약 B-5).

승인 안 된 주문이 실행기에 도달하는 모든 경로가 막혀 있음을 증명한다:
1. ApprovedOrder를 직접 생성 → PermissionError
2. 실행기에 일반 Order를 전달 → TypeError
3. RiskManager.approve를 거치면 정상 체결
"""

import pytest

from quant_platform.backtest.costs import CostModel
from quant_platform.execution.base import Portfolio, SimulatedExecutor
from quant_platform.risk.manager import (ApprovedOrder, Order, PortfolioState,
                                         RiskManager, Side)
from quant_platform.utils.config import RiskConfig


def _state(equity=100_000.0):
    return PortfolioState(cash=equity, positions={}, last_prices={},
                          equity=equity, peak_equity=equity,
                          day_start_equity=equity)


def _order(qty=10.0, price=100.0):
    return Order("AAPL", Side.BUY, qty, price, "2024-01-02")


def test_approved_order_cannot_be_constructed_directly():
    with pytest.raises(PermissionError):
        ApprovedOrder(order=_order(), checks_passed=())


def test_approved_order_with_fake_token_rejected():
    with pytest.raises(PermissionError):
        ApprovedOrder(order=_order(), checks_passed=(), _token=object())


def test_executor_rejects_plain_order():
    executor = SimulatedExecutor(CostModel(1.0, 5.0))
    with pytest.raises(TypeError, match="ApprovedOrder"):
        executor.execute(_order(), 100.0, Portfolio(cash=100_000))


def test_approved_path_works():
    rm = RiskManager(RiskConfig())
    decision = rm.approve(_order(), _state())
    assert decision.ok
    pf = Portfolio(cash=100_000)
    fill = SimulatedExecutor(CostModel(1.0, 5.0)).execute(
        decision.approved, 100.0, pf)
    assert fill.qty == 10
    assert pf.positions["AAPL"] == 10
    assert pf.cash < 100_000 - 10 * 100.0  # 슬리피지+수수료로 정가보다 더 나감
