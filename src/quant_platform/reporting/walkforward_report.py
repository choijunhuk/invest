"""Walk-forward / 과최적화 리포트.

과최적화 방지의 핵심은 '전체 분포 공개'다 (하드 제약 C-10):
- 윈도우별 모든 파라미터 조합의 IS 성과 분포 (min/중앙값/max)
- 선택된 파라미터의 IS 성과 vs 같은 파라미터의 OOS 성과 (열화 정도)
- 윈도우마다 선택된 파라미터가 널뛰면 그 자체가 과최적화 신호다
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from quant_platform.backtest.metrics import summarize
from quant_platform.research.walkforward import WalkForwardResult
from quant_platform.utils.config import Config
from quant_platform.utils.logging import get_logger

logger = get_logger()


def write_walkforward_report(wf: WalkForwardResult, config: Config,
                             output_dir: str | Path,
                             strategy_label: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_is = pd.DataFrame([r for w in wf.windows for r in w.insample_records])
    all_is.to_csv(out / "insample_all_combos.csv", index=False)

    # IS Sharpe 분포 히스토그램 (전 윈도우 합산)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(all_is[f"is_{wf.selection_metric}"].dropna(), bins=30)
    ax.set_title(f"In-sample {wf.selection_metric} distribution (all combos, all windows)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "is_distribution.png", dpi=120)
    plt.close(fig)

    # OOS stitched equity
    fig, ax = plt.subplots(figsize=(11, 5))
    eq = wf.stitched_oos_equity
    ax.plot(eq.index, eq / eq.iloc[0])
    ax.set_title("Stitched out-of-sample equity (walk-forward)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "oos_equity.png", dpi=120)
    plt.close(fig)

    oos_summary = summarize(eq, [], 0)
    metric = wf.selection_metric

    lines = [f"# Walk-forward 리포트 — {strategy_label}", "",
             f"- 윈도우: train {wf.windows[0].train_start}~ / test {wf.windows[0].test_start}~ 형태로 {len(wf.windows)}개",
             f"- 선택 지표: in-sample {metric}",
             f"- 설정 스냅샷 해시: `{config.snapshot_hash()}`", ""]

    if config.data.source == "synthetic":
        lines += ["🚨 **합성 데이터 데모** — 실제 시장 성과가 아님.", ""]

    lines += ["## 이어붙인 OOS 성과 (이것이 '정직한' 추정치)", "",
              f"- CAGR {oos_summary['cagr']:.2%}, MDD {oos_summary['mdd']:.2%}, "
              f"Sharpe {oos_summary['sharpe']:.2f}, Sortino {oos_summary['sortino']:.2f}", "",
              "![oos](oos_equity.png)", ""]

    lines += ["## 윈도우별 IS 분포 vs 선택 조합의 OOS 성과", "",
              "IS 최고 성과와 OOS 성과의 격차가 과최적화의 크기다. "
              "선택 파라미터가 윈도우마다 널뛰는 것도 경고 신호다.", ""]

    rows = []
    for w in wf.windows:
        is_scores = pd.Series([r[f"is_{metric}"] for r in w.insample_records])
        rows.append({
            "window": w.window_id,
            "test": f"{w.test_start}~{w.test_end}",
            f"IS {metric} min": round(is_scores.min(), 2),
            f"IS {metric} 중앙값": round(is_scores.median(), 2),
            f"IS {metric} max(선택)": round(is_scores.max(), 2),
            "선택 파라미터": str(w.chosen_params),
            f"OOS {metric}": round(w.oos_metrics[metric], 2),
        })
    lines += [pd.DataFrame(rows).to_markdown(index=False), "",
              "![dist](is_distribution.png)", "",
              "전체 조합 원자료: `insample_all_combos.csv`", ""]

    # 파라미터 성과 지형 heatmap — 그리드가 정확히 2차원일 때만.
    # '뾰족한 최적점'(인접 셀과 성과가 급변)은 과최적화 신호,
    # 완만한 고원이면 파라미터 선택이 노이즈에 덜 민감하다는 뜻이다.
    param_cols = [c for c in all_is.columns
                  if c != "window" and not c.startswith("is_")]
    if len(param_cols) == 2:
        p1, p2 = param_cols
        pivot = all_is.pivot_table(index=p1, columns=p2,
                                   values=f"is_{metric}", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(pivot.columns)), pivot.columns)
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.set_xlabel(p2)
        ax.set_ylabel(p1)
        ax.set_title(f"Mean in-sample {metric} (all windows)")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.iloc[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="white", fontsize=8)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out / "param_heatmap.png", dpi=120)
        plt.close(fig)
        lines += ["## 파라미터 성과 지형 (전 윈도우 평균)", "",
                  "뾰족한 최적점(주변보다 홀로 높은 셀)은 과최적화 신호, "
                  "완만한 고원은 선택이 노이즈에 강건하다는 신호다.", "",
                  "![heatmap](param_heatmap.png)", ""]

    # 자동 과최적화 진단
    is_best = pd.Series([max(r[f"is_{metric}"] for r in w.insample_records)
                         for w in wf.windows])
    oos = pd.Series([w.oos_metrics[metric] for w in wf.windows])
    decay = float((is_best - oos).mean())
    lines += ["## 자동 진단", "",
              f"- IS(선택) 대비 OOS {metric} 평균 열화: **{decay:.2f}**",
              "- 열화가 IS 분포의 산포보다 크면 파라미터 선택이 노이즈를 학습했을 가능성이 높다.", ""]

    path = out / "walkforward_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("walk-forward 리포트 생성", path=str(path))
    return path
