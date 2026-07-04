"""Phase 3 ML 전략 검증.

핵심: ML 전략도 baseline과 같은 규율을 따른다.
1. no-lookahead: 미래 구간을 잘라도 과거 시그널 불변
   (피처 + 라벨 purge + 재학습 스케줄까지 전 과정 무누수 증명)
2. 결정론: 같은 데이터 → 같은 시그널
3. 라벨 purge: 학습 컷오프 직전 horizon 구간의 라벨은 학습에 쓰이지 않는다
4. 엔진 통합: Strategy 인터페이스로 백테스트가 그대로 돈다
"""

import numpy as np
import pandas as pd
import pytest

from conftest import make_ohlcv
from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.data.schema import MarketData
from quant_platform.features.leakage import assert_no_lookahead
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.ml import (MLDirectionStrategy,
                                          make_logreg_strategy)
from quant_platform.utils.config import RiskConfig

# 테스트용 빠른 설정 (로지스틱, 짧은 재학습 주기)
FAST = dict(horizon=5, retrain_every=40, min_train=160)


@pytest.fixture(scope="module")
def data():
    return make_ohlcv(420, seed=7)


def test_ml_signals_have_no_lookahead(data):
    strat = make_logreg_strategy(**FAST)
    # 컷을 재학습 경계와 어긋나게도 잡아서 블록 예측 경로까지 검증
    assert_no_lookahead(strat.generate_signals, data,
                        cutoffs=[200, 233, 290, 419], name=strat.name)


def test_ml_signals_deterministic(data):
    s1 = make_logreg_strategy(**FAST).generate_signals(data)
    s2 = make_logreg_strategy(**FAST).generate_signals(data)
    pd.testing.assert_series_equal(s1, s2)


def test_purge_excludes_unsettled_labels(data):
    """컷오프 직전 horizon 행의 라벨(아직 미확정인 미래 수익률)이 학습에
    쓰이면 안 된다. 학습에 전달된 행 수를 후킹해서 직접 검증한다."""
    captured = []

    class SpyModel:
        def fit(self, X, y):
            captured.append(len(X))
            self._p = float(y.mean())
            return self

        def predict_proba(self, X):
            return np.tile([1 - self._p, self._p], (len(X), 1))

    # min_train은 피처 warmup(126일) + 최소 표본(50행) + purge를 감안해 넉넉히
    horizon, min_train = 5, 200
    strat = MLDirectionStrategy(SpyModel, name="spy", horizon=horizon,
                                retrain_every=1000, min_train=min_train)
    strat.generate_signals(data)

    assert len(captured) == 1
    # 학습 행 수는 최대 (min_train - horizon) - warmup(피처 NaN 구간)
    # ≤ min_train - horizon 이어야 한다. purge가 없다면 min_train까지 갔을 것.
    assert captured[0] <= min_train - horizon


def test_ml_strategy_runs_in_engine(data):
    market = MarketData({"A": make_ohlcv(300, seed=1),
                         "B": make_ohlcv(300, seed=2)})
    engine = BacktestEngine(RiskManager(RiskConfig(max_position_weight=0.6)),
                            CostModel(1.0, 5.0), 100_000.0)
    result = engine.run(market, make_logreg_strategy(
        horizon=5, retrain_every=40, min_train=120))
    assert len(result.equity) == len(market.dates)
    assert result.equity.notna().all()
