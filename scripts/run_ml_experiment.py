"""Phase 3 진입점: ML 전략 3종 vs baseline 5종 비교.

정직성 원칙 (ML 실험 설계):
- ML의 equity 곡선은 롤링 재학습 구조상 전체가 out-of-sample이다
  (t 시점 시그널은 t 이전 데이터로 학습된 모델만 사용).
- baseline을 이기지 못하면 이기지 못했다고 보고한다. 그것이 결과다.
- 모델 3종을 모두 보고한다 — 잘 나온 하나만 골라 보고하는 것 자체가
  선택 편향(multiple testing)이다.

사용법:
    uv run python scripts/run_ml_experiment.py [config 경로]
"""

from __future__ import annotations

import sys

from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import BacktestEngine
from quant_platform.data.loader import fetch_ohlcv, load_universe
from quant_platform.reporting.report import write_comparison_report
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.baselines import default_baselines
from quant_platform.strategies.ml import default_ml_strategies
from quant_platform.utils.config import load_config
from quant_platform.utils.logging import get_logger, setup_logging


def main() -> None:
    setup_logging()
    logger = get_logger()
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/default.yaml")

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

    strategies = default_baselines() + default_ml_strategies()
    results = []
    for s in strategies:
        logger.info("실행", strategy=s.name)
        results.append(engine.run(market, s))

    bench_close = bench_df["adj_close"].reindex(market.dates).ffill()
    benchmark_equity = cfg.backtest.initial_cash * bench_close / bench_close.iloc[0]

    report = write_comparison_report(
        results, benchmark_equity, cfg,
        f"{cfg.reporting.output_dir}/ml_experiment",
        title="ML vs Baseline 비교 리포트 (ML equity는 롤링 재학습 = 전체 OOS)")
    print(f"\n리포트: {report}")

    # 정직한 결론을 stdout에도 요약
    from quant_platform.backtest.metrics import summarize
    bh = next(r for r in results if r.strategy_name == "buy_and_hold")
    bh_sharpe = summarize(bh.equity, bh.round_trips, 0)["sharpe"]
    print("\n[정직성 체크] ML vs buy_and_hold Sharpe:")
    for r in results:
        if r.strategy_name.startswith("ml_"):
            s = summarize(r.equity, r.round_trips, 0)["sharpe"]
            verdict = "이김" if s > bh_sharpe else "못 이김"
            print(f"  {r.strategy_name}: {s:.2f} vs {bh_sharpe:.2f} → {verdict}")


if __name__ == "__main__":
    main()
