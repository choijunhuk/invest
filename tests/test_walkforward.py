"""Walk-forward 검증 (하드 제약 C-10).

- 분할이 시계열 순서를 지키는가 (train 끝 < test 시작, 셔플 없음)
- 모든 파라미터 조합의 IS 성과가 기록되는가 (최고 하나만 보고 금지)
- 파라미터 선택이 in-sample 데이터에만 의존하는가
  (test 구간 데이터를 바꿔도 선택 결과가 변하지 않아야 한다)
"""

import numpy as np
import pandas as pd
import pytest

from conftest import make_ohlcv
from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.data.schema import MarketData
from quant_platform.research.walkforward import expand_grid, run_walk_forward
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.baselines import MACrossover
from quant_platform.utils.config import RiskConfig

GRID = {"fast": [5, 10], "slow": [20, 40]}
TRAIN, TEST, WARMUP = 150, 50, 60


def _engine():
    return BacktestEngine(RiskManager(RiskConfig(max_position_weight=0.6)),
                          CostModel(1.0, 5.0), 100_000.0)


def _market(n=420):
    return MarketData({"A": make_ohlcv(n, seed=1), "B": make_ohlcv(n, seed=2)})


@pytest.fixture(scope="module")
def wf():
    return run_walk_forward(_market(), MACrossover, GRID, _engine(),
                            train_days=TRAIN, test_days=TEST, warmup_days=WARMUP)


def test_windows_are_time_ordered(wf):
    for w in wf.windows:
        assert w.train_end < w.test_start  # train은 항상 test보다 과거
    for a, b in zip(wf.windows, wf.windows[1:]):
        assert a.test_end < b.test_start or a.test_end <= b.test_start


def test_all_combos_reported_per_window(wf):
    n_combos = len(expand_grid(GRID))
    for w in wf.windows:
        assert len(w.insample_records) == n_combos


def test_chosen_params_from_grid(wf):
    combos = expand_grid(GRID)
    for w in wf.windows:
        assert w.chosen_params in combos


def test_stitched_oos_covers_all_test_windows(wf):
    total_test_days = sum(len(w.oos_equity) for w in wf.windows)
    assert len(wf.stitched_oos_equity) == total_test_days


def test_selection_ignores_test_data():
    """윈도우 0의 test 구간 가격을 크게 바꿔도 선택 파라미터는 동일해야 한다."""
    base = _market()
    wf1 = run_walk_forward(base, MACrossover, GRID, _engine(),
                           train_days=TRAIN, test_days=TEST, warmup_days=WARMUP)

    tampered = {}
    boundary = base.dates[TRAIN]  # 윈도우 0의 test 시작일
    for t, df in base.frames.items():
        df2 = df.copy()
        mask = df2.index >= boundary
        for col in ["open", "high", "low", "close", "adj_close"]:
            df2.loc[mask, col] *= 3.0  # test 이후 데이터만 크게 왜곡
        tampered[t] = df2
    wf2 = run_walk_forward(MarketData(tampered), MACrossover, GRID, _engine(),
                           train_days=TRAIN, test_days=TEST, warmup_days=WARMUP)

    assert wf1.windows[0].chosen_params == wf2.windows[0].chosen_params
