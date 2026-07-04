"""페이퍼 트레이딩 검증 (Phase 4).

핵심 증명:
1. 상태 영속화: 저장 → 로드 후 계좌가 동일하다
2. 같은 날 재실행해도 중복 체결이 없다 (멱등성)
3. 백테스트와 페이퍼가 같은 데이터에서 같은 포지션에 도달한다
   ("같은 전략, 같은 리스크, 같은 주문 생성" 설계 원칙의 증명)
"""

import pandas as pd
import pytest

from conftest import make_ohlcv
from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.data.schema import MarketData
from quant_platform.execution.paper import PaperAccount, PaperTradingSession
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.baselines import MACrossover
from quant_platform.utils.config import RiskConfig

RISK = RiskConfig(max_position_weight=0.6)
COST = CostModel(1.0, 5.0)
CASH = 100_000.0


def _market(n):
    return MarketData({"A": make_ohlcv(n, seed=11), "B": make_ohlcv(n, seed=22)})


def _session(tmp_path):
    acc = PaperAccount.load(tmp_path / "acct.json", CASH)
    return PaperTradingSession(acc, RiskManager(RISK), COST)


def test_state_roundtrip(tmp_path):
    s = _session(tmp_path)
    s.run_daily_cycle(_market(120), MACrossover(10, 30))
    loaded = PaperAccount.load(s.account.path, CASH)
    assert loaded.portfolio.cash == s.account.portfolio.cash
    assert loaded.portfolio.positions == s.account.portfolio.positions
    assert loaded.last_processed_date == s.account.last_processed_date
    assert len(loaded.portfolio.fills) == len(s.account.portfolio.fills)


def test_same_day_rerun_is_idempotent(tmp_path):
    s = _session(tmp_path)
    m = _market(120)
    first = s.run_daily_cycle(m, MACrossover(10, 30))
    n_fills = len(s.account.portfolio.fills)
    second = s.run_daily_cycle(m, MACrossover(10, 30))
    assert first["status"] == "ok"
    assert second["status"] == "already_processed"
    assert len(s.account.portfolio.fills) == n_fills


def test_paper_matches_backtest_positions(tmp_path):
    """day 60~119를 하루씩 페이퍼로 돌린 결과 == 같은 구간 백테스트 결과."""
    n = 120
    full = _market(n)
    strat = MACrossover(10, 30)

    # 백테스트: 전체 구간 한 번에
    engine = BacktestEngine(RiskManager(RISK), COST, CASH)
    bt = engine.run(full, strat)

    # 페이퍼: 데이터가 하루씩 도착하는 상황 재현
    s = _session(tmp_path)
    for day in range(2, n + 1):
        partial = MarketData({t: df.iloc[:day] for t, df in full.frames.items()})
        s.run_daily_cycle(partial, strat)

    # 최종 포지션/체결 수/현금이 일치해야 한다
    bt_positions = {}
    for f in bt.fills:
        bt_positions[f.ticker] = bt_positions.get(f.ticker, 0.0) + (
            f.qty if f.side.value == "buy" else -f.qty)
    bt_positions = {t: q for t, q in bt_positions.items() if abs(q) > 1e-9}

    assert s.account.portfolio.positions == pytest.approx(bt_positions)
    assert len(s.account.portfolio.fills) == len(bt.fills)
    assert s.account.portfolio.cash == pytest.approx(pf_cash_from_bt(bt, CASH))


def pf_cash_from_bt(bt, initial_cash):
    cash = initial_cash
    for f in bt.fills:
        if f.side.value == "buy":
            cash -= f.fill_price * f.qty + f.commission
        else:
            cash += f.fill_price * f.qty - f.commission
    return cash


def test_seed_from_holdings_roundtrip(tmp_path):
    path = tmp_path / "seeded.json"
    acc = PaperAccount.seed_from_holdings(
        path, cash=5000.0,
        holdings={"AAPL": {"qty": 10, "avg_price": 200.0},
                  "NVDA": {"qty": 25}},
        last_close={"AAPL": 280.0, "NVDA": 160.0})
    assert acc.portfolio.positions == {"AAPL": 10.0, "NVDA": 25.0}
    assert acc.portfolio.cost_basis["AAPL"] == 10 * 200.0
    assert acc.portfolio.cost_basis["NVDA"] == 25 * 160.0   # 평단 없으면 종가
    assert acc.peak_equity == 5000.0 + 10 * 280.0 + 25 * 160.0
    loaded = PaperAccount.load(path, 0.0)
    assert loaded.portfolio.positions == acc.portfolio.positions
    assert loaded.portfolio.cash == 5000.0


def test_seed_refuses_to_overwrite(tmp_path):
    path = tmp_path / "seeded.json"
    PaperAccount.seed_from_holdings(path, 100.0, {}, {})
    import pytest
    with pytest.raises(FileExistsError):
        PaperAccount.seed_from_holdings(path, 100.0, {}, {})
