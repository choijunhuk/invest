"""백테스트 비교 리포트 (markdown + PNG 차트).

산출물:
- report.md : 지표 요약 테이블, 전략별 월별 수익, 거부 주문 요약, 경고
- equity_curves.png / drawdowns.png
- config_snapshot.json : 재현용 설정 스냅샷 (하드 제약 D-13)

경고 자동 포함 (하드 제약 C-9):
- 생존자 편향: 유니버스가 '현재' 대형주 기준이면 그 자체가 편향이다.
- 비용 0 설정 경고.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 서버 환경에서 GUI 없이 렌더링
import matplotlib.pyplot as plt
import pandas as pd

from quant_platform.backtest.engine import BacktestResult
from quant_platform.backtest.metrics import (drawdown_series,
                                             monthly_returns_table,
                                             sharpe_block_bootstrap_ci,
                                             summarize)
from quant_platform.utils.config import Config
from quant_platform.utils.logging import get_logger

logger = get_logger()

SURVIVORSHIP_WARNING = (
    "⚠️ **생존자 편향 경고**: 이 유니버스는 '오늘 기준' 대형주로 구성되어 "
    "상장폐지/편출 종목이 빠져 있습니다. 백테스트 수익률은 상방으로 편향될 "
    "수 있습니다. 자세한 내용은 docs/DATA_LIMITATIONS.md 참고."
)


def _metrics_table(results: list[BacktestResult],
                   benchmark_equity: pd.Series) -> pd.DataFrame:
    rows = {}
    for r in results:
        s = summarize(r.equity, r.round_trips, len(r.fills), benchmark_equity)
        lo, hi = sharpe_block_bootstrap_ci(r.equity)
        s["sharpe_95ci"] = f"{lo:.2f}~{hi:.2f}"
        rows[r.strategy_name] = s
    bench = summarize(benchmark_equity, [], 0)
    lo, hi = sharpe_block_bootstrap_ci(benchmark_equity)
    bench["sharpe_95ci"] = f"{lo:.2f}~{hi:.2f}"
    rows["benchmark(SPY B&H)"] = bench
    df = pd.DataFrame(rows).T
    pct_cols = ["total_return", "cagr", "mdd", "win_rate",
                "benchmark_cagr", "excess_cagr_vs_benchmark"]
    for c in df.columns:
        if c in pct_cols:
            df[c] = df[c].map(lambda v: f"{v:.2%}" if pd.notna(v) else "-")
        elif c in ("sharpe", "sortino", "calmar", "profit_factor"):
            df[c] = df[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    return df


def _plot_equity(results: list[BacktestResult], benchmark: pd.Series,
                 path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    for r in results:
        ax.plot(r.equity.index, r.equity / r.equity.iloc[0], label=r.strategy_name)
    ax.plot(benchmark.index, benchmark / benchmark.iloc[0],
            label="SPY buy&hold", color="black", linestyle="--", alpha=0.6)
    ax.set_title("Equity curves (normalized)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_drawdowns(results: list[BacktestResult], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    for r in results:
        dd = drawdown_series(r.equity)
        ax.plot(dd.index, dd, label=r.strategy_name, alpha=0.8)
    ax.set_title("Drawdowns")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_comparison_report(results: list[BacktestResult],
                            benchmark_equity: pd.Series,
                            config: Config,
                            output_dir: str | Path,
                            title: str = "Baseline 전략 비교 리포트") -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    _plot_equity(results, benchmark_equity, out / "equity_curves.png")
    _plot_drawdowns(results, out / "drawdowns.png")
    (out / "config_snapshot.json").write_text(config.snapshot_json(), encoding="utf-8")

    lines = [f"# {title}", ""]
    lines += [f"- 기간: {results[0].equity.index[0].date()} ~ {results[0].equity.index[-1].date()}",
              f"- 유니버스: {', '.join(config.data.universe)} (벤치마크: {config.data.benchmark})",
              f"- 초기 자본: {config.backtest.initial_cash:,.0f}",
              f"- 비용: 수수료 {config.backtest.commission_bps}bp + 슬리피지 {config.backtest.slippage_bps}bp, 체결: 시그널 다음 봉 시가",
              "- 벤치마크는 비용 없는 지수 보유 성과 (엔진/리스크 한도 미적용)",
              f"- 설정 스냅샷 해시: `{config.snapshot_hash()}` (config_snapshot.json)",
              ""]

    lines += ["## 경고", "", SURVIVORSHIP_WARNING, ""]
    if config.data.source == "synthetic":
        lines += ["🚨 **합성 데이터**: 이 리포트는 시드 고정 합성 데이터로 만든 "
                  "파이프라인 데모입니다. 실제 시장 성과가 아니며, 전략 우열 "
                  "판단에 사용해서는 안 됩니다.", ""]
    if config.backtest.is_costless:
        lines += ["🚨 **비용 0 설정**: 이 결과는 거래 비용이 반영되지 않아 실제보다 낙관적입니다.", ""]

    lines += ["## 지표 요약", "",
              _metrics_table(results, benchmark_equity).to_markdown(), "",
              "`sharpe_95ci`: 블록 부트스트랩(월 단위 블록, 1000회) 95% 신뢰구간. "
              "구간이 0을 포함하면 그 Sharpe는 우연과 구분되지 않는다.", ""]

    lines += ["## 차트", "",
              "![equity](equity_curves.png)", "", "![drawdown](drawdowns.png)", ""]

    lines += ["## 전략별 상세", ""]
    for r in results:
        lines += [f"### {r.strategy_name}", "",
                  f"- 파라미터: `{r.params}`",
                  f"- 체결 {len(r.fills)}건, 거부된 주문 {len(r.rejected_orders)}건", ""]
        if r.rejected_orders:
            reasons = pd.Series([reason for _, _, reason in r.rejected_orders])
            top = reasons.str.split(":").str[0].value_counts().head(5)
            lines += ["거부 사유 상위:", ""]
            lines += [f"- {k}: {v}건" for k, v in top.items()]
            lines += [""]
        mt = monthly_returns_table(r.equity)
        if not mt.empty:
            lines += ["월별 수익률:", "",
                      mt.map(lambda v: f"{v:.1%}" if pd.notna(v) else "").to_markdown(), ""]

    path = out / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("리포트 생성", path=str(path))
    return path
