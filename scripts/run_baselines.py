"""Phase 1 진입점: baseline 5종 백테스트 + 비교 리포트 생성.

사용법:
    uv run python scripts/run_baselines.py [config 경로]
"""

from __future__ import annotations

import sys

from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.data.loader import fetch_ohlcv, load_universe
from quant_platform.modes import resolve_execution_mode
from quant_platform.risk.manager import RiskManager
from quant_platform.reporting.report import write_comparison_report
from quant_platform.strategies.baselines import (TimeSeriesMomentum,
                                                 default_baselines)
from quant_platform.strategies.cross_sectional import CrossSectionalMomentum
from quant_platform.strategies.overlays import (RegimeFilterOverlay,
                                                VolatilityTargetOverlay)
from quant_platform.utils.config import load_config
from quant_platform.utils.logging import get_logger, setup_logging


def main() -> None:
    setup_logging()
    logger = get_logger()
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/default.yaml")

    # 실행 모드 확인 — 이 스크립트는 백테스트 전용이지만, 모드 해석 경로를
    # 항상 통과시키는 것이 규율이다 (하드 제약 A).
    resolution = resolve_execution_mode(
        cfg.mode, cfg.live_trading_enabled,
        universe_summary=f"{cfg.data.universe[0]}+{len(cfg.data.universe) - 1}",
        amount_summary=f"{cfg.backtest.initial_cash:.0f}USD",
    )
    logger.info("실행 모드", mode=resolution.mode.value,
                config_hash=cfg.snapshot_hash())

    market = load_universe(cfg.data.universe, cfg.data.start, cfg.data.end,
                           cfg.data.cache_dir, source=cfg.data.source)
    bench_df = fetch_ohlcv(cfg.data.benchmark, cfg.data.start, cfg.data.end,
                           cfg.data.cache_dir, source=cfg.data.source)

    engine = BacktestEngine(
        risk_manager=RiskManager(cfg.risk),
        cost_model=CostModel(cfg.backtest.commission_bps, cfg.backtest.slippage_bps),
        initial_cash=cfg.backtest.initial_cash,
        allow_short=cfg.backtest.allow_short,
    )

    # baseline 5종 + 최고 수익/최악 낙폭인 ts_momentum의 리스크 오버레이 변형.
    # 레짐 필터는 벤치마크(SPY) 200일선 기준이라 bench_df가 필요하다.
    strategies = default_baselines() + [
        RegimeFilterOverlay(TimeSeriesMomentum(), bench_df),
        VolatilityTargetOverlay(TimeSeriesMomentum()),
        VolatilityTargetOverlay(RegimeFilterOverlay(TimeSeriesMomentum(), bench_df)),
        CrossSectionalMomentum(),
    ]
    results = [engine.run(market, s) for s in strategies]

    # 벤치마크: 비용 없는 지수(SPY) 보유 성과. 포트폴리오용 리스크 한도
    # (종목당 20% 등)를 단일 지수에 적용하는 것은 의미가 없으므로 엔진을
    # 거치지 않고 수정종가로 직접 계산한다. 리포트에 가정을 명시한다.
    bench_close = bench_df["adj_close"].reindex(market.dates).ffill()
    benchmark_equity = cfg.backtest.initial_cash * bench_close / bench_close.iloc[0]

    report = write_comparison_report(results, benchmark_equity, cfg,
                                     cfg.reporting.output_dir)
    print(f"\n리포트 생성 완료: {report}")


if __name__ == "__main__":
    main()
