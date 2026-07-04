"""페이퍼 트레이딩 대시보드 HTML 생성.

사용법:
    uv run python scripts/build_dashboard.py [config 경로] [--replay N]

- 페이퍼 계좌 상태(state/paper_account.json)가 있으면 그대로 사용.
- 없고 --replay N이 주어지면 최근 N 거래일을 하루씩 재생해 계좌를 만든다
  (데모/초기 구축용 — 리플레이도 동일한 전략·리스크 코드를 쓴다).
- 산출물: reports/dashboard.html (브라우저로 열면 됨, 서버 불필요)
"""

from __future__ import annotations

import sys

from quant_platform.backtest.costs import CostModel
from quant_platform.data.loader import load_universe
from quant_platform.data.schema import MarketData
from quant_platform.execution.paper import PaperAccount, PaperTradingSession
from quant_platform.reporting.dashboard import build_dashboard
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.baselines import MACrossover
from quant_platform.utils.config import load_config
from quant_platform.utils.logging import get_logger, setup_logging

OUT_PATH = "reports/dashboard.html"


def state_path_for(source: str) -> str:
    """합성 데모 계좌와 실데이터 계좌는 절대 섞이면 안 된다."""
    return ("state/paper_account.json" if source != "synthetic"
            else "state/paper_account_demo.json")


def main() -> None:
    setup_logging()
    logger = get_logger()
    args = [a for a in sys.argv[1:]]
    replay = 0
    if "--replay" in args:
        i = args.index("--replay")
        replay = int(args[i + 1])
        del args[i:i + 2]
    cfg = load_config(args[0] if args else "config/paper.yaml")

    market = load_universe(cfg.data.universe, cfg.data.start, cfg.data.end,
                           cfg.data.cache_dir, source=cfg.data.source)

    account = PaperAccount.load(state_path_for(cfg.data.source),
                                cfg.backtest.initial_cash)
    if not account.equity_history and replay > 0:
        logger.info("계좌 이력 없음 → 리플레이로 데모 계좌 구성", days=replay)
        session = PaperTradingSession(
            account, RiskManager(cfg.risk),
            CostModel(cfg.backtest.commission_bps, cfg.backtest.slippage_bps))
        strategy = MACrossover()
        n = len(market.dates)
        for day in range(max(2, n - replay), n + 1):
            partial = MarketData({t: df.iloc[:day] for t, df in market.frames.items()})
            session.run_daily_cycle(partial, strategy)

    demo_note = None
    if cfg.data.source == "synthetic":
        demo_note = ("⚠️ 합성 데이터 데모 — 시드 고정 가상 시세로 만든 화면입니다. "
                     "실제 시장 가격/수익이 아닙니다. 실데이터 환경에서는 같은 명령이 "
                     "yfinance 시세로 렌더링됩니다.")

    out = build_dashboard(account, market, cfg.backtest.initial_cash, OUT_PATH,
                          mode_label="PAPER · 합성 데모" if cfg.data.source == "synthetic" else "PAPER",
                          demo_note=demo_note)
    print(f"대시보드: {out}")


if __name__ == "__main__":
    main()
