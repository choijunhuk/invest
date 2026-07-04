"""성과 지표 (하드 제약 C-11: 예측 정확도 단독 보고 금지).

모든 전략 비교는 CAGR, MDD, Sharpe, Sortino, Calmar, 승률, 손익비,
거래 횟수, 벤치마크 대비 성과로 한다.
연율화는 252 거래일 기준, 무위험 수익률은 0으로 단순화 (비교 목적이므로
모든 전략에 동일하게 적용되면 순위는 변하지 않는다).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    years = (len(equity) - 1) / TRADING_DAYS
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) if years > 0 else 0.0


def max_drawdown(equity: pd.Series) -> float:
    dd = equity / equity.cummax() - 1
    return float(dd.min()) if len(dd) else 0.0


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def sharpe(equity: pd.Series) -> float:
    r = equity.pct_change().dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sortino(equity: pd.Series) -> float:
    r = equity.pct_change().dropna()
    downside = r[r < 0]
    if len(r) < 2 or len(downside) == 0 or downside.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / downside.std(ddof=1) * np.sqrt(TRADING_DAYS))


def calmar(equity: pd.Series) -> float:
    mdd = abs(max_drawdown(equity))
    return float(cagr(equity) / mdd) if mdd > 0 else 0.0


def trade_stats(round_trips: list[dict]) -> dict:
    """라운드트립(진입→완전 청산) 기준 승률/손익비."""
    if not round_trips:
        return {"win_rate": 0.0, "profit_factor": 0.0, "round_trips": 0}
    pnls = np.array([t["pnl"] for t in round_trips])
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]
    gross_loss = abs(losses.sum())
    return {
        "win_rate": float(len(wins) / len(pnls)),
        "profit_factor": float(wins.sum() / gross_loss) if gross_loss > 0 else float("inf"),
        "round_trips": len(pnls),
    }


def summarize(equity: pd.Series, round_trips: list[dict], n_fills: int,
              benchmark_equity: pd.Series | None = None) -> dict:
    s = {
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": cagr(equity),
        "mdd": max_drawdown(equity),
        "sharpe": sharpe(equity),
        "sortino": sortino(equity),
        "calmar": calmar(equity),
        "n_fills": n_fills,
        **trade_stats(round_trips),
    }
    if benchmark_equity is not None:
        s["benchmark_cagr"] = cagr(benchmark_equity)
        s["excess_cagr_vs_benchmark"] = s["cagr"] - s["benchmark_cagr"]
    return s


def monthly_returns_table(equity: pd.Series) -> pd.DataFrame:
    """연 × 월 수익률 테이블 (리포트용)."""
    monthly = equity.resample("ME").last().pct_change().dropna()
    return (monthly.to_frame("ret")
            .assign(year=lambda d: d.index.year, month=lambda d: d.index.month)
            .pivot_table(index="year", columns="month", values="ret"))
