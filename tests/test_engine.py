"""테스트 계획 3, 4번: 비용 모델 반영 + 백테스트 결정론.

추가로 RiskManager의 개별 규칙(비중/노출/서킷 브레이커/fat-finger)과
엔진의 기본 동작(체결 발생, equity 곡선 생성)도 검증한다.
"""

import pandas as pd
import pytest

from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.risk.manager import (Order, PortfolioState, RiskManager,
                                         Side)
from quant_platform.strategies.baselines import BuyAndHold, MACrossover
from quant_platform.utils.config import RiskConfig


def _engine(commission=1.0, slippage=5.0, risk=None):
    return BacktestEngine(
        risk_manager=RiskManager(risk or RiskConfig(max_position_weight=0.5)),
        cost_model=CostModel(commission, slippage),
        initial_cash=100_000.0,
    )


def test_engine_runs_and_produces_equity(market):
    result = _engine().run(market, BuyAndHold())
    assert len(result.equity) == len(market.dates)
    assert result.equity.iloc[0] > 0
    assert len(result.fills) >= len(market.tickers)  # 최소 진입 체결


def test_costs_reduce_performance(market):
    """테스트 계획 3번: 같은 데이터·전략에서 비용이 있으면 성과가 나빠야 한다."""
    strat = MACrossover(10, 30)
    costless = _engine(commission=0.0, slippage=0.0).run(market, strat)
    costly = _engine(commission=10.0, slippage=20.0).run(market, strat)
    assert costly.equity.iloc[-1] < costless.equity.iloc[-1]


def test_backtest_is_deterministic(market):
    """테스트 계획 4번: 같은 config + 같은 데이터 → 같은 결과."""
    r1 = _engine().run(market, MACrossover(10, 30))
    r2 = _engine().run(market, MACrossover(10, 30))
    pd.testing.assert_series_equal(r1.equity, r2.equity)
    assert len(r1.fills) == len(r2.fills)


def test_signal_executes_next_bar_not_same_bar(market):
    """시그널 다음 봉 시가 체결: 첫 체결일은 둘째 날 이후여야 한다."""
    result = _engine().run(market, BuyAndHold())
    first_fill_date = pd.Timestamp(result.fills[0].date)
    assert first_fill_date > market.dates[0]


# ---- RiskManager 개별 규칙 --------------------------------------------

def _state(**kw):
    base = dict(cash=100_000.0, positions={}, last_prices={"AAPL": 100.0},
                equity=100_000.0, peak_equity=100_000.0,
                day_start_equity=100_000.0)
    base.update(kw)
    return PortfolioState(**base)


@pytest.fixture
def rm():
    return RiskManager(RiskConfig())


def test_fat_finger_qty_rejected(rm):
    d = rm.approve(Order("AAPL", Side.BUY, -5, 100.0, "d"), _state())
    assert not d.ok and "수량" in d.rejection_reason


def test_fat_finger_price_deviation_rejected(rm):
    d = rm.approve(Order("AAPL", Side.BUY, 10, 150.0, "d"), _state())
    assert not d.ok and "가격 이탈" in d.rejection_reason


def test_oversized_order_rejected(rm):
    d = rm.approve(Order("AAPL", Side.BUY, 300, 100.0, "d"), _state())
    assert not d.ok and "명목가액" in d.rejection_reason


def test_position_weight_limit(rm):
    # 25% 상한(max_order_equity_pct) 아래이면서 20% 비중 한도는 넘는 주문
    d = rm.approve(Order("AAPL", Side.BUY, 220, 100.0, "d"), _state())
    assert not d.ok and "비중" in d.rejection_reason


def test_gross_exposure_limit(rm):
    state = _state(cash=5_000.0,
                   positions={"MSFT": 950.0},
                   last_prices={"AAPL": 100.0, "MSFT": 100.0})
    d = rm.approve(Order("AAPL", Side.BUY, 100, 100.0, "d"), state)
    assert not d.ok and "노출" in d.rejection_reason


def test_daily_loss_limit_blocks_buys_but_not_sells(rm):
    state = _state(equity=96_000.0, day_start_equity=100_000.0,
                   positions={"AAPL": 100.0})
    buy = rm.approve(Order("AAPL", Side.BUY, 10, 100.0, "d"), state)
    sell = rm.approve(Order("AAPL", Side.SELL, 100, 100.0, "d"), state)
    assert not buy.ok and "일일 손실" in buy.rejection_reason
    assert sell.ok  # 청산은 언제나 가능해야 한다


def test_mdd_circuit_breaker_blocks_buys_but_not_sells(rm):
    state = _state(equity=75_000.0, peak_equity=100_000.0,
                   day_start_equity=75_000.0, positions={"AAPL": 100.0})
    buy = rm.approve(Order("AAPL", Side.BUY, 10, 100.0, "d"), state)
    sell = rm.approve(Order("AAPL", Side.SELL, 100, 100.0, "d"), state)
    assert not buy.ok and "서킷 브레이커" in buy.rejection_reason
    assert sell.ok
