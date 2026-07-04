"""대시보드 렌더러 검증: 리플레이 계좌로부터 HTML이 올바르게 생성되는지."""

from conftest import make_ohlcv
from quant_platform.backtest.costs import CostModel
from quant_platform.data.schema import MarketData
from quant_platform.execution.paper import PaperAccount, PaperTradingSession
from quant_platform.reporting.dashboard import build_dashboard
from quant_platform.risk.manager import RiskManager
from quant_platform.strategies.baselines import MACrossover
from quant_platform.utils.config import RiskConfig


def test_dashboard_builds_with_positions(tmp_path):
    market = MarketData({"AAA": make_ohlcv(200, seed=3),
                         "BBB": make_ohlcv(200, seed=4)})
    acc = PaperAccount.load(tmp_path / "acct.json", 100_000.0)
    session = PaperTradingSession(acc, RiskManager(RiskConfig(max_position_weight=0.6)),
                                  CostModel(1.0, 5.0))
    for day in range(150, 201):
        partial = MarketData({t: df.iloc[:day] for t, df in market.frames.items()})
        session.run_daily_cycle(partial, MACrossover(10, 30))

    out = build_dashboard(acc, market, 100_000.0, tmp_path / "dash.html",
                          demo_note="테스트")
    html = out.read_text(encoding="utf-8")

    assert "평균매수가" in html and "총 평가액" in html
    assert "AAA" in html and "BBB" in html
    assert "<svg" in html and "candle" in html
    assert "nan" not in html.lower().replace("tabular-nums", "")
    assert 'data-theme="dark"' in html  # 테마 토큰 존재


def test_dashboard_builds_with_empty_account(tmp_path):
    market = MarketData({"AAA": make_ohlcv(100, seed=3)})
    acc = PaperAccount.load(tmp_path / "acct.json", 100_000.0)
    out = build_dashboard(acc, market, 100_000.0, tmp_path / "dash.html")
    html = out.read_text(encoding="utf-8")
    assert "보유 종목 없음" in html and "체결 이력 없음" in html
