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


def sharpe_block_bootstrap_ci(equity: pd.Series, n_boot: int = 1000,
                              block: int = 21, ci: float = 0.95,
                              seed: int = 0) -> tuple[float, float]:
    """블록 부트스트랩 Sharpe 신뢰구간 — '우연히 좋은 결과'와 구분하는 장치.

    - 일별 수익률을 block일(기본 1개월) 단위로 복원추출해 자기상관을 보존한다.
      iid 부트스트랩은 변동성 군집을 무시해 구간을 과소평가한다.
    - seed 고정으로 결정론 유지 (같은 equity → 같은 구간).
    - 구간이 0을 포함하면 그 Sharpe는 우연과 구분되지 않는다.
    """
    rets = equity.pct_change().dropna().to_numpy()
    n = len(rets)
    if n < block * 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        sample = np.concatenate([rets[s:s + block] for s in starts])[:n]
        sd = sample.std()
        stats[b] = sample.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    alpha = (1.0 - ci) / 2
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return float(lo), float(hi)
