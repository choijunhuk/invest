"""페이퍼 트레이딩 (Phase 4).

설계:
- 백테스트와 **같은 전략 코드, 같은 RiskManager, 같은 주문 생성 함수**
  (backtest.engine.iter_rebalance_orders), 같은 SimulatedExecutor를 쓴다.
  페이퍼 전용 로직은 '상태 영속화'와 '하루 단위 사이클'뿐이다.
- 가상 계좌 상태는 JSON 파일로 영속화한다 (state/paper_account.json).
  일봉 전략에 DB는 과설계라 판단 — 파일이면 diff로 이력 추적도 된다.
- 사이클 규칙 (백테스트와 동일한 체결 가정):
  전일(t-1) 종가까지의 데이터로 시그널 계산 → 당일(t) 시가로 체결.
  장 마감 후 실행하면 t 시가는 이미 확정된 과거 값이므로 누수가 없다.
- 같은 날짜에 두 번 실행해도 중복 체결되지 않는다 (last_processed_date).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from quant_platform.backtest.costs import CostModel
from quant_platform.backtest.engine import iter_rebalance_orders
from quant_platform.data.schema import MarketData
from quant_platform.execution.base import Fill, Portfolio, SimulatedExecutor
from quant_platform.risk.manager import PortfolioState, RiskManager, Side
from quant_platform.utils.logging import get_logger

logger = get_logger()


class PaperAccount:
    """Portfolio + 영속화 + 페이퍼 사이클에 필요한 이력 값."""

    def __init__(self, initial_cash: float, path: str | Path):
        self.path = Path(path)
        self.portfolio = Portfolio(cash=initial_cash)
        self.peak_equity = initial_cash
        self.last_processed_date: str | None = None
        self.prev_close_prices: dict[str, float] = {}
        self.equity_history: list[list] = []  # [date_str, equity] — 대시보드/리포트용

    # ---- 영속화 ----------------------------------------------------
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pf = self.portfolio
        payload = {
            "cash": pf.cash,
            "positions": pf.positions,
            "cost_basis": pf.cost_basis,
            "fills": [ {**asdict(f), "side": f.side.value} for f in pf.fills ],
            "round_trips": pf.round_trips,
            "peak_equity": self.peak_equity,
            "last_processed_date": self.last_processed_date,
            "prev_close_prices": self.prev_close_prices,
            "equity_history": self.equity_history,
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, initial_cash: float) -> "PaperAccount":
        acc = cls(initial_cash, path)
        p = Path(path)
        if not p.exists():
            logger.info("새 페이퍼 계좌 생성", path=str(p), cash=initial_cash)
            return acc
        d = json.loads(p.read_text(encoding="utf-8"))
        pf = acc.portfolio
        pf.cash = d["cash"]
        pf.positions = d["positions"]
        pf.cost_basis = d["cost_basis"]
        pf.fills = [Fill(**{**f, "side": Side(f["side"])}) for f in d["fills"]]
        pf.round_trips = d["round_trips"]
        acc.peak_equity = d["peak_equity"]
        acc.last_processed_date = d["last_processed_date"]
        acc.prev_close_prices = d["prev_close_prices"]
        acc.equity_history = d.get("equity_history", [])
        return acc


class PaperTradingSession:
    def __init__(self, account: PaperAccount, risk: RiskManager,
                 cost_model: CostModel):
        self.account = account
        self.risk = risk
        self.executor = SimulatedExecutor(cost_model)

    def run_daily_cycle(self, market: MarketData, strategy) -> dict:
        """가장 최근 거래일 하루치를 처리하고 결과 요약을 반환한다."""
        acc, pf = self.account, self.account.portfolio
        dates = market.dates
        if len(dates) < 2:
            return {"status": "not_enough_data"}

        today = dates[-1]
        date_str = str(today.date())
        if acc.last_processed_date and date_str <= acc.last_processed_date:
            logger.info("이미 처리된 날짜 — 건너뜀", date=date_str)
            return {"status": "already_processed", "date": date_str}

        tickers = market.tickers
        opens = market.panel("open")
        closes = market.panel("close")
        open_px = {t: float(opens.iloc[-1][t]) for t in tickers}
        prev_close = {t: float(closes.iloc[-2][t]) for t in tickers}
        if not acc.prev_close_prices:
            acc.prev_close_prices = prev_close

        # 전일 종가까지의 데이터로 시그널 (마지막 행 제외 = t-1까지)
        signals = {}
        for t in tickers:
            sig = strategy.generate_signals(market.frames[t].iloc[:-1])
            signals[t] = max(0.0, float(sig.iloc[-1]))  # 숏 미지원 (backtest와 동일)

        day_start_equity = pf.equity(acc.prev_close_prices or prev_close)
        fills, rejected = [], []
        orders = iter_rebalance_orders(signals, pf.positions, open_px,
                                       lambda: pf.equity(open_px),
                                       len(tickers), date_str)
        for order in orders:
            state = PortfolioState(
                cash=pf.cash, positions=dict(pf.positions),
                last_prices=dict(prev_close),
                equity=pf.equity(open_px),
                peak_equity=acc.peak_equity,
                day_start_equity=day_start_equity,
            )
            decision = self.risk.approve(order, state)
            if decision.ok:
                fills.append(self.executor.execute(
                    decision.approved, open_px[order.ticker], pf))
            else:
                rejected.append((order.ticker, decision.rejection_reason))

        close_px = {t: float(closes.iloc[-1][t]) for t in tickers}
        equity = pf.equity(close_px)
        acc.peak_equity = max(acc.peak_equity, equity)
        acc.last_processed_date = date_str
        acc.prev_close_prices = close_px
        acc.equity_history.append([date_str, equity])
        acc.save()

        summary = {"status": "ok", "date": date_str, "equity": equity,
                   "cash": pf.cash, "n_fills": len(fills),
                   "n_rejected": len(rejected), "rejected": rejected,
                   "positions": dict(pf.positions)}
        logger.info("페이퍼 사이클 완료", **{k: v for k, v in summary.items()
                                            if k not in ("rejected", "positions")})
        return summary


def write_daily_report(summary: dict, strategy_name: str,
                       output_dir: str | Path) -> Path | None:
    """일일 페이퍼 트레이딩 리포트 (포지션, 손익, 거부 사유)."""
    if summary.get("status") != "ok":
        return None
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# 페이퍼 트레이딩 일일 리포트 — {summary['date']}", "",
             f"- 전략: {strategy_name}",
             f"- 평가액: {summary['equity']:,.2f} (현금 {summary['cash']:,.2f})",
             f"- 체결 {summary['n_fills']}건 / 거부 {summary['n_rejected']}건", "",
             "## 포지션", ""]
    if summary["positions"]:
        lines += [f"- {t}: {q:,.0f}주" for t, q in summary["positions"].items()]
    else:
        lines += ["- (없음)"]
    if summary["rejected"]:
        lines += ["", "## 거부된 주문", ""]
        lines += [f"- {t}: {reason}" for t, reason in summary["rejected"]]
    path = out / f"paper_{summary['date']}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
