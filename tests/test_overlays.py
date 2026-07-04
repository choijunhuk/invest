"""변동성 타게팅 오버레이 검증."""

import numpy as np
import pandas as pd

from conftest import make_ohlcv
from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.data.schema import MarketData
from quant_platform.features.leakage import assert_no_lookahead
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.baselines import BuyAndHold, MACrossover
from quant_platform.strategies.overlays import (RegimeFilterOverlay,
                                                 VolatilityTargetOverlay)
from quant_platform.utils.config import RiskConfig


def test_overlay_has_no_lookahead():
    strat = VolatilityTargetOverlay(MACrossover(10, 30))
    assert_no_lookahead(strat.generate_signals, make_ohlcv(400), name=strat.name)


def test_overlay_scales_down_in_high_vol():
    # 변동성이 목표(연 15%)보다 훨씬 높은 데이터 → 배율이 1보다 작아야 한다
    data = make_ohlcv(300, vol=0.03)  # 연 ~48% 변동성
    sig = VolatilityTargetOverlay(BuyAndHold(), 0.15).generate_signals(data)
    active = sig[50:]
    assert (active > 0).all()
    assert (active < 1.0).all()


def test_overlay_caps_at_one():
    # 초저변동성 데이터에서도 배율은 1.0을 넘지 않는다 (레버리지 금지)
    data = make_ohlcv(300, vol=0.001)
    sig = VolatilityTargetOverlay(BuyAndHold(), 0.15).generate_signals(data)
    assert (sig <= 1.0 + 1e-12).all()


def test_overlay_reduces_realized_volatility_in_engine():
    market = MarketData({"A": make_ohlcv(400, seed=5, vol=0.03),
                         "B": make_ohlcv(400, seed=6, vol=0.03)})
    # 2종목 유니버스라 종목당 50% 진입 — 주문 상한도 그에 맞게 열어준다
    engine = BacktestEngine(
        RiskManager(RiskConfig(max_position_weight=0.6, max_order_equity_pct=0.6)),
        CostModel(1.0, 5.0), 100_000.0)
    raw = engine.run(market, BuyAndHold())
    scaled = engine.run(market, VolatilityTargetOverlay(BuyAndHold(), 0.10))
    raw_vol = raw.equity.pct_change().std()
    scaled_vol = scaled.equity.pct_change().std()
    assert scaled_vol < raw_vol  # 목표 변동성 축소가 실제로 작동


def test_regime_overlay_has_no_lookahead():
    bench = make_ohlcv(400, seed=7)
    strat = RegimeFilterOverlay(BuyAndHold(), bench, ma_window=50)
    assert_no_lookahead(strat.generate_signals, make_ohlcv(400), name=strat.name)


def test_regime_overlay_blocks_in_downtrend():
    # 뚜렷한 하락장 벤치마크 → SMA 아래 → 시그널 차단
    bench = make_ohlcv(400, seed=8, drift=-0.004)
    strat = RegimeFilterOverlay(BuyAndHold(), bench, ma_window=50)
    sig = strat.generate_signals(make_ohlcv(400))
    assert (sig[100:] == 0.0).mean() > 0.95


def test_regime_overlay_passes_in_uptrend():
    # 뚜렷한 상승장 벤치마크 → warmup 이후 기반 시그널 그대로 통과
    bench = make_ohlcv(400, seed=9, drift=0.004)
    data = make_ohlcv(400)
    base_sig = BuyAndHold().generate_signals(data)
    sig = RegimeFilterOverlay(BuyAndHold(), bench, ma_window=50).generate_signals(data)
    assert (sig[100:] == base_sig[100:]).mean() > 0.9


def test_regime_overlay_risk_off_scale():
    # risk_off_scale=0.5면 차단 대신 절반 비중
    bench = make_ohlcv(400, seed=8, drift=-0.004)
    strat = RegimeFilterOverlay(BuyAndHold(), bench, ma_window=50, risk_off_scale=0.5)
    sig = strat.generate_signals(make_ohlcv(400))
    assert set(sig.unique()) <= {0.5, 1.0}
    assert (sig[100:] == 0.5).mean() > 0.95
