"""Phase 2 진입점: MA 크로스오버 파라미터의 walk-forward 탐색.

사용법:
    uv run python scripts/run_walkforward.py [config 경로]
"""

from __future__ import annotations

import sys

from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.data.loader import load_universe
from quant_platform.reporting.walkforward_report import write_walkforward_report
from quant_platform.research.walkforward import run_walk_forward
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.baselines import MACrossover
from quant_platform.utils.config import load_config
from quant_platform.utils.logging import setup_logging

PARAM_GRID = {
    "fast": [10, 20, 30, 50],
    "slow": [60, 100, 150, 200],
}


def main() -> None:
    setup_logging()
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/default.yaml")
    market = load_universe(cfg.data.universe, cfg.data.start, cfg.data.end,
                           cfg.data.cache_dir, source=cfg.data.source)

    engine = BacktestEngine(
        risk_manager=RiskManager(cfg.risk),
        cost_model=CostModel(cfg.backtest.commission_bps, cfg.backtest.slippage_bps),
        initial_cash=cfg.backtest.initial_cash,
        allow_short=cfg.backtest.allow_short,
    )

    wf = run_walk_forward(
        market,
        strategy_factory=MACrossover,
        param_grid=PARAM_GRID,
        engine=engine,
        train_days=504, test_days=126, warmup_days=250,
    )
    report = write_walkforward_report(
        wf, cfg, f"{cfg.reporting.output_dir}/walkforward_ma",
        strategy_label="MACrossover")
    print(f"\nwalk-forward 리포트: {report}")


if __name__ == "__main__":
    main()
