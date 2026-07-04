"""이벤트 기반(일 단위 루프) 백테스트 엔진.

왜 벡터화 대신 이벤트 루프인가 (DECISIONS.md):
- 하드 제약 B-5는 "모든 주문이 RiskManager를 통과"를 요구한다. 리스크 검사는
  주문 시점의 계좌 상태(equity, 낙폭, 당일 손익)에 의존하므로 경로 의존적이고,
  이를 벡터화로 정확히 표현하기 어렵다. 일봉 10종목 수준에서 루프 성능은
  전혀 문제가 되지 않는다.

체결 규칙 (하드 제약 C-7, 미래 데이터 누수 방지):
- t일 종가까지의 데이터로 시그널 계산 → t+1일 시가에 체결.
- 주문은 "목표 상태와 실제 보유가 불일치할 때"만 발생한다
  (목표 롱인데 미보유 → 진입, 목표 현금인데 보유 → 청산).
  보유 중 미세 리밸런싱은 하지 않는다 — 매일 리밸런싱하면 비용이
  비현실적으로 누적되기 때문. 또한 이 방식은 거부된 주문(서킷 브레이커 등)이
  다음 날 자연스럽게 재평가되도록 한다.
- 진입 수량 = (equity × 1/종목수) ÷ 체결가 를 내림한 정수 주식 수.
- 매도 먼저, 매수 나중 (매도 대금으로 매수 자금 확보).

결정론: 난수를 쓰지 않으므로 같은 config+데이터 → 같은 결과.
tests/test_determinism.py가 검증한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quant_platform.backtest.costs import CostModel
from quant_platform.data.schema import MarketData
from quant_platform.execution.base import Portfolio, SimulatedExecutor
from quant_platform.risk.manager import (Order, PortfolioState, RiskManager,
                                         Side)
from quant_platform.utils.logging import get_logger

logger = get_logger()


def iter_rebalance_orders(signals: dict[str, float], positions: dict[str, float],
                          open_px: dict[str, float], equity_fn, n_universe: int,
                          date_str: str):
    """목표 시그널 vs 실제 보유의 불일치에서 주문을 만들어낸다.

    백테스트 엔진과 페이퍼 트레이딩이 이 함수를 공유한다 — "같은 전략,
    같은 리스크, 같은 주문 생성"이라는 설계 원칙의 실체.
    매도(청산) 먼저, 매수 나중 (매도 대금으로 매수 자금 확보).
    equity_fn: 주문 시점 equity를 게으르게 평가 (앞선 체결 반영 위해).
    """
    for phase_sell in (True, False):
        for t, target in signals.items():
            held = positions.get(t, 0.0)
            if phase_sell and target == 0.0 and held > 0:
                yield Order(t, Side.SELL, held, open_px[t], date_str)
            elif not phase_sell and target > 0.0 and held == 0:
                qty = int((target / n_universe) * equity_fn() / open_px[t])
                if qty > 0:
                    yield Order(t, Side.BUY, float(qty), open_px[t], date_str)


@dataclass
class BacktestResult:
    strategy_name: str
    params: dict
    equity: pd.Series                      # 일별 equity (종가 기준)
    fills: list = field(default_factory=list)
    round_trips: list = field(default_factory=list)
    rejected_orders: list = field(default_factory=list)  # (date, ticker, reason)


class BacktestEngine:
    def __init__(self, risk_manager: RiskManager, cost_model: CostModel,
                 initial_cash: float, allow_short: bool = False):
        self.risk = risk_manager
        self.executor = SimulatedExecutor(cost_model)
        self.initial_cash = initial_cash
        self.allow_short = allow_short

    def run(self, market: MarketData, strategy) -> BacktestResult:
        tickers = market.tickers
        opens = market.panel("open")
        closes = market.panel("close")
        dates = market.dates
        n = len(tickers)

        # 시그널은 티커별로 한 번에 계산한다. 전략 함수 자체의 no-lookahead는
        # tests/test_leakage.py가 별도로 증명하므로 여기서는 안심하고 벡터화.
        # 횡단면 전략(유니버스 전체를 봐야 하는 전략)은 패널 인터페이스 사용.
        if hasattr(strategy, "generate_signal_panel"):
            signals = (strategy.generate_signal_panel(market)
                       .reindex(index=dates, columns=tickers).fillna(0.0))
        else:
            signals = pd.DataFrame(
                {t: strategy.generate_signals(market.frames[t]) for t in tickers},
                index=dates,
            ).fillna(0.0)
        if not self.allow_short:
            signals = signals.clip(lower=0.0)

        pf = Portfolio(cash=self.initial_cash)
        equity_curve: list[float] = []
        rejected: list[tuple] = []
        peak_equity = self.initial_cash
        prev_close_prices = dict.fromkeys(tickers, 0.0)

        for i in range(len(dates)):
            date = dates[i]
            date_str = str(date.date())
            open_px = {t: float(opens.iloc[i][t]) for t in tickers}

            if i > 0:
                # t-1일 종가 시그널 → 오늘(t일) 시가 체결.
                sig = signals.iloc[i - 1]
                day_start_equity = pf.equity(prev_close_prices)

                orders = iter_rebalance_orders(
                    {t: float(sig[t]) for t in tickers}, pf.positions,
                    open_px, lambda: pf.equity(open_px), n, date_str)
                for order in orders:
                    state = PortfolioState(
                        cash=pf.cash, positions=dict(pf.positions),
                        last_prices=dict(prev_close_prices),
                        equity=pf.equity(open_px),
                        peak_equity=peak_equity,
                        day_start_equity=day_start_equity,
                    )
                    decision = self.risk.approve(order, state)
                    if decision.ok:
                        self.executor.execute(decision.approved,
                                              open_px[order.ticker], pf)
                    else:
                        rejected.append((date_str, order.ticker,
                                         decision.rejection_reason))

            close_px = {t: float(closes.iloc[i][t]) for t in tickers}
            eq = pf.equity(close_px)
            equity_curve.append(eq)
            peak_equity = max(peak_equity, eq)
            prev_close_prices = close_px

        result = BacktestResult(
            strategy_name=strategy.name, params=strategy.params(),
            equity=pd.Series(equity_curve, index=dates, name=strategy.name),
            fills=pf.fills, round_trips=pf.round_trips, rejected_orders=rejected,
        )
        logger.info("백테스트 완료", strategy=strategy.name,
                    final_equity=round(result.equity.iloc[-1], 2),
                    fills=len(pf.fills), rejected=len(rejected))
        return result
