"""Walk-forward 파라미터 탐색 (하드 제약 C-10: 과최적화 방지).

원칙:
- in-sample(train) / out-of-sample(test)은 항상 시계열 순서로 분리한다.
  무작위 셔플 분할은 이 모듈에 존재하지 않는다.
- 최고 성과 하나만 보고하지 않는다: 모든 파라미터 조합의 IS 성과 분포를
  윈도우별로 기록하고 리포트에 포함한다.
- OOS 평가 시 test 시작 전 warmup 구간 데이터를 시그널 계산용으로 제공한다.
  warmup은 test 시점 기준 전부 '과거'이므로 누수가 아니다 — 오히려 warmup
  없이 test 첫 N일의 시그널을 0으로 만드는 것이 더 왜곡이다.

동작:
  [train N일 | test M일] 윈도우를 M일씩 앞으로 굴리며,
  각 윈도우에서 (1) 전 조합을 train에서 백테스트 → 선택 지표로 1개 선택
  (2) 선택된 조합을 test에서 백테스트 → OOS equity를 이어붙인다.
  이어붙인 OOS equity가 "미래에 실제로 겪었을 법한" 성과 추정치다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import pandas as pd

from quant_platform.backtest.engine import BacktestEngine
from quant_platform.backtest.metrics import summarize
from quant_platform.data.schema import MarketData
from quant_platform.utils.logging import get_logger

logger = get_logger()


@dataclass
class WindowResult:
    window_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    # 모든 조합의 IS 성과 (과최적화 리포트의 핵심 — 분포 전체 공개)
    insample_records: list[dict] = field(default_factory=list)
    chosen_params: dict = field(default_factory=dict)
    oos_metrics: dict = field(default_factory=dict)
    oos_equity: pd.Series | None = None


@dataclass
class WalkForwardResult:
    windows: list[WindowResult]
    stitched_oos_equity: pd.Series
    selection_metric: str


def expand_grid(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in product(*grid.values())]


def run_walk_forward(
    market: MarketData,
    strategy_factory: Callable[..., object],   # params -> Strategy
    param_grid: dict[str, list],
    engine: BacktestEngine,
    train_days: int = 504,     # 약 2년
    test_days: int = 126,      # 약 6개월
    warmup_days: int = 150,    # 최대 지표 윈도우보다 커야 함
    selection_metric: str = "sharpe",
) -> WalkForwardResult:
    dates = market.dates
    combos = expand_grid(param_grid)
    if not combos:
        raise ValueError("파라미터 그리드가 비어 있습니다")

    windows: list[WindowResult] = []
    oos_pieces: list[pd.Series] = []
    wid = 0
    start = 0
    while start + train_days + test_days <= len(dates):
        tr_s, tr_e = dates[start], dates[start + train_days - 1]
        te_s = dates[start + train_days]
        te_e = dates[start + train_days + test_days - 1]

        w = WindowResult(wid, str(tr_s.date()), str(tr_e.date()),
                         str(te_s.date()), str(te_e.date()))

        # (1) in-sample: 전 조합 평가 — train 구간 데이터만 사용
        train_market = market.window(tr_s, tr_e)
        best, best_score = None, float("-inf")
        for params in combos:
            strat = strategy_factory(**params)
            res = engine.run(train_market, strat)
            m = summarize(res.equity, res.round_trips, len(res.fills))
            record = {"window": wid, **params,
                      **{f"is_{k}": v for k, v in m.items()}}
            w.insample_records.append(record)
            if m[selection_metric] > best_score:
                best, best_score = params, m[selection_metric]

        # (2) out-of-sample: 선택된 조합만 test 구간에서 평가.
        # warmup은 test 이전의 과거 데이터 — 시그널 계산용일 뿐 성과에는
        # test 구간만 반영한다.
        warm_s = dates[max(0, start + train_days - warmup_days)]
        oos_market = market.window(warm_s, te_e)
        strat = strategy_factory(**best)
        res = engine.run(oos_market, strat)
        oos_equity = res.equity.loc[te_s:te_e]
        w.chosen_params = best
        w.oos_metrics = summarize(oos_equity, [], 0)
        w.oos_equity = oos_equity

        logger.info("walk-forward 윈도우 완료", window=wid,
                    chosen=best, oos_sharpe=round(w.oos_metrics["sharpe"], 2))
        windows.append(w)
        oos_pieces.append(oos_equity.pct_change().fillna(0.0))
        wid += 1
        start += test_days

    if not windows:
        raise ValueError("데이터가 train+test 한 윈도우에도 부족합니다")

    # OOS 수익률을 이어붙여 하나의 equity 곡선으로 (윈도우 경계에서 리셋 없음)
    stitched_rets = pd.concat(oos_pieces)
    stitched = (1 + stitched_rets).cumprod() * engine.initial_cash
    return WalkForwardResult(windows=windows, stitched_oos_equity=stitched,
                             selection_metric=selection_metric)
