"""횡단면 모멘텀 검증 (패널 인터페이스 + no-lookahead + 엔진 통합)."""

import pandas as pd

from conftest import make_ohlcv
from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.data.schema import MarketData
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.cross_sectional import CrossSectionalMomentum
from quant_platform.utils.config import RiskConfig


def _market(n_tickers: int = 6, n: int = 400) -> MarketData:
    return MarketData({f"T{i}": make_ohlcv(n, seed=200 + i)
                       for i in range(n_tickers)})


def test_panel_no_lookahead_by_truncation():
    # t 시점 시그널은 미래 데이터 절단에 불변이어야 한다
    market = _market()
    strat = CrossSectionalMomentum(lookback=60, top_k=2)
    full = strat.generate_signal_panel(market)
    cut = 250
    truncated = MarketData({t: df.iloc[:cut] for t, df in market.frames.items()})
    part = strat.generate_signal_panel(truncated)
    pd.testing.assert_frame_equal(full.iloc[:cut], part)


def test_selects_top_k_with_scale():
    # 강한 상승 종목이 선택되고, 시그널 값은 0 또는 n/k
    frames = {"UP": make_ohlcv(300, seed=1, drift=0.004),
              "FLAT": make_ohlcv(300, seed=2, drift=0.0),
              "DOWN": make_ohlcv(300, seed=3, drift=-0.004)}
    market = MarketData(frames)
    sig = CrossSectionalMomentum(lookback=60, top_k=1).generate_signal_panel(market)
    active = sig.iloc[100:]
    assert (active["UP"] == 3.0).mean() > 0.9        # n/k = 3/1
    assert (active["DOWN"] == 0.0).mean() > 0.9
    assert set(sig.stack().unique()) <= {0.0, 3.0}


def test_warmup_has_no_position():
    market = _market()
    sig = CrossSectionalMomentum(lookback=60, top_k=2).generate_signal_panel(market)
    assert (sig.iloc[:60] == 0.0).all().all()


def test_engine_runs_panel_strategy():
    market = _market()
    engine = BacktestEngine(
        RiskManager(RiskConfig(max_position_weight=0.55,
                               max_order_equity_pct=0.55)),
        CostModel(1.0, 5.0), 100_000.0)
    result = engine.run(market, CrossSectionalMomentum(lookback=60, top_k=2))
    assert len(result.fills) > 0
    assert len(result.equity) == len(market.dates)
