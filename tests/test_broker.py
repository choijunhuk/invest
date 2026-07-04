"""Phase 5 검증: 실계좌 경로는 기본 도달 불가 (하드 제약 A-4).

증명 항목:
1. LiveUnlock은 직접 생성 불가 (3중 잠금 통과로만 발급)
2. create_broker는 live 잠금 미통과 시 항상 DryRunBroker
3. 3중 잠금을 통과해도 API 키 없으면 실계좌 어댑터 생성 실패
4. 키가 있어도 주문 전송(_transmit)은 NotImplementedError — 범위 밖
5. DryRunBroker도 ApprovedOrder만 받는다
"""

import pytest

from quant_platform.execution.broker import (AlpacaLiveBroker, DryRunBroker,
                                             create_broker)
from quant_platform.modes import (LIVE_ENV_VALUE, LIVE_ENV_VAR, LiveUnlock,
                                  resolve_execution_mode)
from quant_platform.risk.manager import Order, PortfolioState, RiskManager, Side
from quant_platform.utils.config import RiskConfig


def _approved():
    rm = RiskManager(RiskConfig())
    state = PortfolioState(cash=100_000, positions={}, last_prices={},
                           equity=100_000, peak_equity=100_000,
                           day_start_equity=100_000)
    return rm.approve(Order("AAPL", Side.BUY, 10, 100.0, "d"), state).approved


def _live_resolution():
    return resolve_execution_mode(
        "live", True, "AAPL+0", "100000USD",
        env={LIVE_ENV_VAR: LIVE_ENV_VALUE},
        prompt_fn=lambda _: "LIVE AAPL+0 100000USD")


def test_live_unlock_cannot_be_forged():
    with pytest.raises(PermissionError):
        LiveUnlock(confirmed_universe="X", confirmed_amount="Y")


def test_backtest_and_paper_get_dryrun_broker():
    for mode in ("backtest", "paper"):
        res = resolve_execution_mode(mode, False, "U", "A", env={})
        assert isinstance(create_broker(res), DryRunBroker)


def test_demoted_live_gets_dryrun_broker():
    res = resolve_execution_mode("live", False, "U", "A", env={})  # 잠금 미충족
    assert isinstance(create_broker(res), DryRunBroker)


def test_unlocked_live_without_api_keys_fails(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY_ID", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET_KEY", raising=False)
    res = _live_resolution()
    assert res.live_unlock is not None
    with pytest.raises(RuntimeError, match="환경변수"):
        create_broker(res)


def test_even_with_keys_transmit_is_not_implemented(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY_ID", "test-key")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "test-secret")
    broker = AlpacaLiveBroker(_live_resolution().live_unlock)
    with pytest.raises(NotImplementedError, match="범위 밖"):
        broker.submit(_approved())


def test_dryrun_broker_rejects_plain_order():
    with pytest.raises(TypeError):
        DryRunBroker().submit(Order("AAPL", Side.BUY, 1, 100.0, "d"))


def test_dryrun_broker_fills_and_tracks_positions():
    b = DryRunBroker(10_000.0)
    r = b.submit(_approved())
    assert r.status == "filled"
    assert b.get_positions() == {"AAPL": 10}
    assert b.get_balance() == pytest.approx(10_000.0 - 1_000.0)
