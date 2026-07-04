"""Phase 4 진입점: 페이퍼 트레이딩 일일 사이클.

장 마감 후 하루 한 번 실행한다 (cron 등 스케줄러에 등록).
사용법:
    uv run python scripts/run_paper.py [config 경로]
"""

from __future__ import annotations

import sys

from quant_platform.backtest.costs import CostModel
from quant_platform.data.loader import load_universe
from quant_platform.execution.paper import (PaperAccount, PaperTradingSession,
                                            write_daily_report)
from quant_platform.modes import ExecutionMode, resolve_execution_mode
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.baselines import MACrossover
from quant_platform.utils.config import load_config
from quant_platform.utils.logging import get_logger, setup_logging

REPORT_DIR = "state/reports"


def state_path_for(source: str) -> str:
    """합성 데모 계좌와 실데이터 계좌는 절대 섞이면 안 된다."""
    return ("state/paper_account.json" if source != "synthetic"
            else "state/paper_account_demo.json")


def main() -> None:
    setup_logging()
    logger = get_logger()
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/paper.yaml")

    resolution = resolve_execution_mode(
        cfg.mode, cfg.live_trading_enabled,
        universe_summary=f"{cfg.data.universe[0]}+{len(cfg.data.universe) - 1}",
        amount_summary=f"{cfg.backtest.initial_cash:.0f}USD",
    )
    if resolution.mode is not ExecutionMode.PAPER:
        logger.error("이 스크립트는 paper 모드 전용입니다",
                     resolved=resolution.mode.value)
        sys.exit(1)

    market = load_universe(cfg.data.universe, cfg.data.start, cfg.data.end,
                           cfg.data.cache_dir, source=cfg.data.source)

    account = PaperAccount.load(state_path_for(cfg.data.source),
                                cfg.backtest.initial_cash)
    session = PaperTradingSession(
        account, RiskManager(cfg.risk),
        CostModel(cfg.backtest.commission_bps, cfg.backtest.slippage_bps))

    # 전략 선택: 우선 MA 크로스오버 기본 파라미터. 향후 walk-forward로
    # 주기 재선택하는 구조로 확장 가능 (연구 결과가 쌓인 뒤).
    strategy = MACrossover()
    summary = session.run_daily_cycle(market, strategy)
    report = write_daily_report(summary, strategy.name, REPORT_DIR)
    if report:
        print(f"일일 리포트: {report}")
    else:
        print(f"처리 결과: {summary['status']}")


if __name__ == "__main__":
    main()
