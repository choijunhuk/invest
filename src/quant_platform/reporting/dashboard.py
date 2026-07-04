"""자체 웹 대시보드 렌더러.

- 외부 라이브러리/CDN 없이 완전 self-contained HTML 하나를 생성한다
  (서버 불필요 — 파일을 브라우저로 열거나 Artifact로 게시하면 끝).
- 차트는 파이썬에서 SVG를 직접 생성한다. 캔들 각각에 <title>을 넣어
  브라우저 네이티브 툴팁으로 OHLC를 보여준다.
- 라이트/다크 테마 모두 지원 (prefers-color-scheme + data-theme 오버라이드).
- 데이터 원천: PaperAccount(포지션·평균매수가·체결·일별 평가액) + MarketData.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quant_platform.data.schema import MarketData
from quant_platform.execution.paper import PaperAccount
from quant_platform.utils.logging import get_logger

logger = get_logger()

# 차트 색 (dataviz 검증기 라이트/다크 서피스 모두 통과: 2026-07-04)
UP, DOWN, ACCENT = "#2fa878", "#e05555", "#4c8dd6"


def _fmt(v: float, nd: int = 2) -> str:
    return f"{v:,.{nd}f}"


def _pct(v: float) -> str:
    return f"{v:+.2%}"


def _pnl_class(v: float) -> str:
    return "up" if v > 0 else ("down" if v < 0 else "")


# ---------------------------------------------------------------- SVG 차트

def _svg_equity(history: list[list], initial_cash: float) -> str:
    if len(history) < 2:
        return "<p class='muted'>평가액 이력이 아직 없습니다 (2일 이상 필요).</p>"
    dates = [h[0] for h in history]
    vals = [h[1] for h in history]
    w, h, pl, pr, pt, pb = 940, 220, 10, 64, 12, 22
    lo = min(min(vals), initial_cash) * 0.998
    hi = max(max(vals), initial_cash) * 1.002
    px = lambda i: pl + (w - pl - pr) * (i / max(1, len(vals) - 1))
    py = lambda v: pt + (h - pt - pb) * (1 - (v - lo) / (hi - lo))

    line = " ".join(f"{'M' if i == 0 else 'L'}{px(i):.1f},{py(v):.1f}"
                    for i, v in enumerate(vals))
    area = f"{line} L{px(len(vals) - 1):.1f},{h - pb} L{pl},{h - pb} Z"
    y0 = py(initial_cash)

    grid, labels = [], []
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        y = py(v)
        grid.append(f"<line x1='{pl}' y1='{y:.1f}' x2='{w - pr}' y2='{y:.1f}' class='grid'/>")
        labels.append(f"<text x='{w - pr + 6}' y='{y + 4:.1f}' class='axis'>{_fmt(v, 0)}</text>")

    pts = []
    step = max(1, len(vals) // 60)
    for i in range(0, len(vals), step):
        pts.append(f"<circle cx='{px(i):.1f}' cy='{py(vals[i]):.1f}' r='7' class='hover-pt'>"
                   f"<title>{dates[i]}  평가액 {_fmt(vals[i])}</title></circle>")
    last_i, last_v = len(vals) - 1, vals[-1]

    return f"""<svg viewBox="0 0 {w} {h}" role="img" aria-label="일별 평가액 곡선">
{''.join(grid)}{''.join(labels)}
<line x1="{pl}" y1="{y0:.1f}" x2="{w - pr}" y2="{y0:.1f}" class="baseline"/>
<text x="{pl + 4}" y="{y0 - 5:.1f}" class="axis">투자원금 {_fmt(initial_cash, 0)}</text>
<path d="{area}" class="eq-area"/><path d="{line}" class="eq-line"/>
<circle cx="{px(last_i):.1f}" cy="{py(last_v):.1f}" r="4" class="eq-dot"/>
<text x="{px(last_i) - 6:.1f}" y="{py(last_v) - 9:.1f}" text-anchor="end" class="eq-label">{_fmt(last_v, 0)}</text>
{''.join(pts)}
<text x="{pl}" y="{h - 6}" class="axis">{dates[0]}</text>
<text x="{w - pr}" y="{h - 6}" text-anchor="end" class="axis">{dates[-1]}</text>
</svg>"""


def _svg_candles(df: pd.DataFrame, fills: list, avg_price: float | None,
                 n_bars: int = 120) -> str:
    tail = df.iloc[-n_bars:]
    w, h, pl, pr, pt, pb = 940, 300, 8, 64, 10, 24
    lo, hi = float(tail["low"].min()), float(tail["high"].max())
    if avg_price:
        lo, hi = min(lo, avg_price), max(hi, avg_price)
    pad = (hi - lo) * 0.04 or 1.0
    lo, hi = lo - pad, hi + pad
    n = len(tail)
    xstep = (w - pl - pr) / n
    bw = max(1.5, xstep * 0.62)
    py = lambda v: pt + (h - pt - pb) * (1 - (v - lo) / (hi - lo))

    grid, labels = [], []
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        y = py(v)
        grid.append(f"<line x1='{pl}' y1='{y:.1f}' x2='{w - pr}' y2='{y:.1f}' class='grid'/>")
        labels.append(f"<text x='{w - pr + 6}' y='{y + 4:.1f}' class='axis'>{_fmt(v)}</text>")

    date_index = {d.date().isoformat(): i for i, d in enumerate(tail.index)}
    candles = []
    for i, (dt, row) in enumerate(tail.iterrows()):
        x = pl + xstep * i + xstep / 2
        o, hh, ll, c = row["open"], row["high"], row["low"], row["close"]
        cls = "up" if c >= o else "down"
        top, bot = py(max(o, c)), py(min(o, c))
        candles.append(
            f"<g class='candle {cls}'>"
            f"<line x1='{x:.1f}' y1='{py(hh):.1f}' x2='{x:.1f}' y2='{py(ll):.1f}'/>"
            f"<rect x='{x - bw / 2:.1f}' y='{top:.1f}' width='{bw:.1f}' "
            f"height='{max(1.0, bot - top):.1f}' rx='0.5' class='body'/>"
            f"<rect x='{x - xstep / 2:.1f}' y='{pt}' width='{xstep:.1f}' "
            f"height='{h - pt - pb}' class='hit'>"
            f"<title>{dt.date()}  시 {_fmt(o)}  고 {_fmt(hh)}  저 {_fmt(ll)}  종 {_fmt(c)}</title>"
            f"</rect></g>")

    marks = []
    for f in fills:
        i = date_index.get(f.date)
        if i is None:
            continue
        x = pl + xstep * i + xstep / 2
        if f.side.value == "buy":
            y = py(float(tail.iloc[i]["low"])) + 8
            marks.append(f"<path d='M{x:.1f},{y} l-5,8 l10,0 z' class='mk-buy'>"
                         f"<title>{f.date} 매수 {f.qty:,.0f}주 @ {_fmt(f.fill_price)}</title></path>")
        else:
            y = py(float(tail.iloc[i]["high"])) - 8
            marks.append(f"<path d='M{x:.1f},{y} l-5,-8 l10,0 z' class='mk-sell'>"
                         f"<title>{f.date} 매도 {f.qty:,.0f}주 @ {_fmt(f.fill_price)}</title></path>")

    avg_line = ""
    if avg_price:
        y = py(avg_price)
        avg_line = (f"<line x1='{pl}' y1='{y:.1f}' x2='{w - pr}' y2='{y:.1f}' class='avg-line'/>"
                    f"<text x='{pl + 4}' y='{y - 5:.1f}' class='avg-label'>평균매수가 {_fmt(avg_price)}</text>")

    return f"""<svg viewBox="0 0 {w} {h}" role="img" aria-label="일봉 캔들 차트">
{''.join(grid)}{''.join(labels)}{''.join(candles)}{avg_line}{''.join(marks)}
<text x="{pl}" y="{h - 8}" class="axis">{tail.index[0].date()}</text>
<text x="{w - pr}" y="{h - 8}" text-anchor="end" class="axis">{tail.index[-1].date()}</text>
</svg>"""


# ---------------------------------------------------------------- HTML

_CSS = """
:root{--bg:#f4f6f8;--surface:#ffffff;--border:#dbe2e8;--ink:#1a2530;--muted:#5d6f80;
--up:#217a56;--down:#c04343;--accent:#3877b8;--warn-bg:#faf3e3;--warn-ink:#7a5c1e;}
@media (prefers-color-scheme: dark){:root{--bg:#0e1318;--surface:#161d24;--border:#232d37;
--ink:#e6edf3;--muted:#93a4b4;--up:#2fa878;--down:#e05555;--accent:#4c8dd6;
--warn-bg:#2a2415;--warn-ink:#d9b96a;}}
:root[data-theme="dark"]{--bg:#0e1318;--surface:#161d24;--border:#232d37;
--ink:#e6edf3;--muted:#93a4b4;--up:#2fa878;--down:#e05555;--accent:#4c8dd6;
--warn-bg:#2a2415;--warn-ink:#d9b96a;}
:root[data-theme="light"]{--bg:#f4f6f8;--surface:#ffffff;--border:#dbe2e8;--ink:#1a2530;
--muted:#5d6f80;--up:#217a56;--down:#c04343;--accent:#3877b8;--warn-bg:#faf3e3;--warn-ink:#7a5c1e;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;}
.wrap{max-width:1000px;margin:0 auto;padding:20px 16px 48px;display:flex;flex-direction:column;gap:16px}
header{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
h1{font-size:19px;margin:0;letter-spacing:-.01em}
h2{font-size:13px;margin:0 0 10px;color:var(--muted);font-weight:600;
text-transform:uppercase;letter-spacing:.06em}
.badge{font-size:11px;font-weight:700;letter-spacing:.08em;padding:3px 9px;border-radius:999px;
background:var(--accent);color:#fff}
.stamp{color:var(--muted);font-size:12px;margin-left:auto}
.banner{background:var(--warn-bg);color:var(--warn-ink);border:1px solid color-mix(in srgb,var(--warn-ink) 30%,transparent);
border-radius:8px;padding:10px 14px;font-size:13px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kpi .k{font-size:12px;color:var(--muted)}
.kpi .v{font-size:21px;font-weight:650;margin-top:2px;
font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums}
.kpi .s{font-size:12px;margin-top:1px;font-family:ui-monospace,monospace;font-variant-numeric:tabular-nums}
.up{color:var(--up)}.down{color:var(--down)}.muted{color:var(--muted)}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;
text-align:right;padding:6px 8px;border-bottom:1px solid var(--border)}
th:first-child,td:first-child{text-align:left}
td{padding:7px 8px;text-align:right;border-bottom:1px solid var(--border);
font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}
tr:last-child td{border-bottom:none}
td.t{font-family:system-ui,sans-serif;font-weight:600}
.scroll{overflow-x:auto}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px}
.tabs button{background:var(--bg);color:var(--muted);border:1px solid var(--border);
border-radius:7px;padding:5px 12px;font:600 12px ui-monospace,monospace;cursor:pointer}
.tabs button[aria-selected="true"]{background:var(--accent);border-color:var(--accent);color:#fff}
.tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.panel{display:none}.panel.active{display:block}
svg{width:100%;height:auto;display:block}
.grid{stroke:var(--border);stroke-width:1}
.axis{fill:var(--muted);font:11px ui-monospace,monospace}
.baseline{stroke:var(--muted);stroke-dasharray:4 4;stroke-width:1}
.eq-area{fill:var(--accent);opacity:.14}
.eq-line{fill:none;stroke:var(--accent);stroke-width:2}
.eq-dot{fill:var(--accent)}
.eq-label{fill:var(--ink);font:600 12px ui-monospace,monospace}
.hover-pt{fill:transparent}.hover-pt:hover{fill:var(--accent);opacity:.55}
.candle.up line{stroke:var(--up)}.candle.up .body{fill:var(--up)}
.candle.down line{stroke:var(--down)}.candle.down .body{fill:var(--down)}
.candle .hit{fill:transparent}.candle:hover .hit{fill:var(--ink);opacity:.06}
.avg-line{stroke:var(--accent);stroke-width:1.5;stroke-dasharray:6 4}
.avg-label{fill:var(--accent);font:600 11px ui-monospace,monospace}
.mk-buy{fill:var(--up);stroke:var(--surface);stroke-width:1.5}
.mk-sell{fill:var(--down);stroke:var(--surface);stroke-width:1.5}
footer{color:var(--muted);font-size:12px;line-height:1.6}
"""

_JS = """
document.querySelectorAll('.tabs button').forEach(btn=>{
  btn.addEventListener('click',()=>{
    document.querySelectorAll('.tabs button').forEach(b=>b.setAttribute('aria-selected','false'));
    document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
    btn.setAttribute('aria-selected','true');
    document.getElementById('panel-'+btn.dataset.t).classList.add('active');
  });
});
"""


def build_dashboard(account: PaperAccount, market: MarketData,
                    initial_cash: float, out_path: str | Path,
                    mode_label: str = "PAPER",
                    demo_note: str | None = None) -> Path:
    pf = account.portfolio
    closes = market.panel("close")
    last_px = {t: float(closes.iloc[-1][t]) for t in market.tickers}
    equity = pf.equity(last_px)
    total_ret = equity / initial_cash - 1
    day_pnl = 0.0
    if len(account.equity_history) >= 2:
        day_pnl = account.equity_history[-1][1] - account.equity_history[-2][1]

    # 보유 종목 테이블
    rows = []
    for t, qty in sorted(pf.positions.items()):
        avg = pf.cost_basis.get(t, 0.0) / qty if qty else 0.0
        cur = last_px.get(t, 0.0)
        value = qty * cur
        pnl = value - pf.cost_basis.get(t, 0.0)
        pnl_pct = cur / avg - 1 if avg else 0.0
        rows.append(f"<tr><td class='t'>{t}</td><td>{qty:,.0f}</td>"
                    f"<td>{_fmt(avg)}</td><td>{_fmt(cur)}</td><td>{_fmt(value)}</td>"
                    f"<td class='{_pnl_class(pnl)}'>{_fmt(pnl)} ({_pct(pnl_pct)})</td>"
                    f"<td>{value / equity:.1%}</td></tr>")
    pos_table = ("<div class='scroll'><table><thead><tr><th>종목</th><th>수량</th>"
                 "<th>평균매수가</th><th>현재가</th><th>평가금액</th><th>평가손익</th>"
                 "<th>비중</th></tr></thead><tbody>"
                 + ("".join(rows) or "<tr><td colspan='7' class='muted'>보유 종목 없음</td></tr>")
                 + "</tbody></table></div>")

    # 종목 탭 + 캔들
    tabs, panels = [], []
    for i, t in enumerate(market.tickers):
        fills_t = [f for f in pf.fills if f.ticker == t]
        qty = pf.positions.get(t, 0.0)
        avg = pf.cost_basis.get(t, 0.0) / qty if qty else None
        sel = "true" if i == 0 else "false"
        tabs.append(f"<button data-t='{i}' aria-selected='{sel}'>{t}</button>")
        panels.append(f"<div class='panel{' active' if i == 0 else ''}' id='panel-{i}'>"
                      + _svg_candles(market.frames[t], fills_t, avg) + "</div>")

    # 최근 체결
    frows = []
    for f in list(reversed(pf.fills))[:25]:
        side_ko = "매수" if f.side.value == "buy" else "매도"
        cls = "up" if f.side.value == "buy" else "down"
        frows.append(f"<tr><td class='t'>{f.date}</td><td class='{cls}'>{side_ko}</td>"
                     f"<td>{f.ticker}</td><td>{f.qty:,.0f}</td>"
                     f"<td>{_fmt(f.fill_price)}</td><td>{_fmt(f.commission)}</td></tr>")
    fill_table = ("<div class='scroll'><table><thead><tr><th>일자</th><th>구분</th><th>종목</th>"
                  "<th>수량</th><th>체결가</th><th>수수료</th></tr></thead><tbody>"
                  + ("".join(frows) or "<tr><td colspan='6' class='muted'>체결 이력 없음</td></tr>")
                  + "</tbody></table></div>")

    banner = f"<div class='banner'>{demo_note}</div>" if demo_note else ""
    kpi = f"""
<div class='kpis'>
 <div class='kpi'><div class='k'>총 평가액</div><div class='v'>{_fmt(equity, 0)}</div>
  <div class='s {_pnl_class(total_ret)}'>{_pct(total_ret)} (원금 {_fmt(initial_cash, 0)})</div></div>
 <div class='kpi'><div class='k'>일간 손익</div><div class='v {_pnl_class(day_pnl)}'>{_fmt(day_pnl, 0)}</div>
  <div class='s muted'>직전 거래일 대비</div></div>
 <div class='kpi'><div class='k'>현금</div><div class='v'>{_fmt(pf.cash, 0)}</div>
  <div class='s muted'>비중 {pf.cash / equity:.1%}</div></div>
 <div class='kpi'><div class='k'>보유 종목</div><div class='v'>{len(pf.positions)}</div>
  <div class='s muted'>체결 누적 {len(pf.fills)}건</div></div>
</div>"""

    # 사이트 공통 네비게이션 — GitHub Pages의 _layouts/default.html과 같은 구성.
    # 대시보드는 Jekyll 처리를 거치지 않는 정적 HTML이라 직접 넣는다 (상대경로).
    nav = """<nav class="sitenav">
<a class="brand" href="../">📈 퀀트 플랫폼</a>
<a href="dashboard.html" aria-current="page">대시보드</a>
<a href="../docs/reports/latest/report.html">실데이터 리포트</a>
<a href="../docs/reports/latest/walkforward_ma/walkforward_report.html">Walk-forward</a>
<a href="../docs/ROADMAP.html">로드맵</a>
</nav>
<style>
.sitenav{position:sticky;top:0;z-index:10;display:flex;gap:4px;flex-wrap:wrap;
  padding:10px 16px;background:#0d1117;border-bottom:1px solid #30363d}
.sitenav a{color:#c9d1d9;text-decoration:none;font-size:14px;font-weight:600;
  padding:6px 12px;border-radius:6px}
.sitenav a:hover{background:#21262d;color:#fff}
.sitenav a.brand{color:#58a6ff}
.sitenav a[aria-current]{background:#21262d;color:#fff}
</style>"""

    html = f"""<title>퀀트 페이퍼 트레이딩 대시보드</title>
<style>{_CSS}</style>
{nav}
<div class="wrap">
<header><h1>퀀트 트레이딩 대시보드</h1><span class="badge">{mode_label}</span>
<span class="stamp">기준일 {account.last_processed_date or '-'}</span></header>
{banner}
{kpi}
<div class="card"><h2>일별 평가액</h2>{_svg_equity(account.equity_history, initial_cash)}</div>
<div class="card"><h2>보유 종목</h2>{pos_table}</div>
<div class="card"><h2>종목 차트 · 일봉 120개 (▲ 매수 / ▼ 매도 체결 표시)</h2>
<div class="tabs" role="tablist">{''.join(tabs)}</div>{''.join(panels)}</div>
<div class="card"><h2>최근 체결 (최대 25건)</h2>{fill_table}</div>
<footer>체결 가정: 전일 종가 시그널 → 당일 시가, 수수료+슬리피지 반영 · 수정주가 기준 ·
모든 주문은 RiskManager 승인 후 체결 · 이 대시보드는 정적 스냅샷이며 실시간 호가가 아닙니다.</footer>
</div>
<script>{_JS}</script>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    logger.info("대시보드 생성", path=str(out), equity=round(equity, 2))
    return out
