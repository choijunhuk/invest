"""실계좌(미래에셋 등) 보유 현황으로 페이퍼 계좌를 초기화한다.

증권사 앱의 해외주식 잔고 화면을 보고 holdings YAML을 만들면,
매일 사이클이 "지금 내 실제 계좌 기준으로 무엇을 사고팔지"를 제안한다.
이 플랫폼은 실계좌에 주문을 전송하지 않는다 (하드 제약 A) —
제안된 주문을 실제로 낼지는 사용자가 증권사 앱에서 직접 결정한다.

사용법:
    cp config/my_holdings.example.yaml my_holdings.yaml   # 편집 후
    uv run python scripts/init_account.py my_holdings.yaml [config 경로]

holdings YAML 형식:
    cash_usd: 3211.45          # 달러 예수금
    positions:
      AAPL: {qty: 10, avg_price: 231.20}   # avg_price는 선택 (달러 평단)
      NVDA: {qty: 25}
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from quant_platform.data.loader import fetch_ohlcv
from quant_platform.execution.paper import PaperAccount
from quant_platform.utils.config import load_config
from quant_platform.utils.logging import get_logger, setup_logging


def main() -> None:
    setup_logging()
    logger = get_logger()
    if len(sys.argv) < 2:
        sys.exit("사용법: uv run python scripts/init_account.py <holdings.yaml> [config]")
    spec = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cfg = load_config(sys.argv[2] if len(sys.argv) > 2 else "config/paper.yaml")

    holdings: dict = spec.get("positions", {}) or {}
    cash = float(spec["cash_usd"])

    last_close = {}
    for t in holdings:
        df = fetch_ohlcv(t, cfg.data.start, cfg.data.end, cfg.data.cache_dir,
                         source=cfg.data.source)
        last_close[t] = float(df["close"].iloc[-1])

    state_path = ("state/paper_account.json" if cfg.data.source != "synthetic"
                  else "state/paper_account_demo.json")
    acc = PaperAccount.seed_from_holdings(state_path, cash, holdings, last_close)

    outside = sorted(set(acc.portfolio.positions) - set(cfg.data.universe))
    if outside:
        logger.warning("유니버스 밖 보유 종목 — 전략이 매매 신호를 내지 않아 "
                       "계속 보유로 남는다. config의 universe에 추가하거나 "
                       "직접 매도 판단할 것", tickers=outside)

    equity = acc.peak_equity
    print(f"\n페이퍼 계좌 초기화 완료: {state_path}")
    print(f"- 평가액: ${equity:,.2f} (현금 ${cash:,.2f} + 주식 ${equity - cash:,.2f})")
    print(f"- 보유: {acc.portfolio.positions}")
    print("다음: uv run python scripts/run_paper.py config/paper.yaml  (매 거래일)")


if __name__ == "__main__":
    main()
