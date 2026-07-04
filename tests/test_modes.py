"""하드 제약 A 검증: live 모드는 3중 잠금이 전부 충족돼야만 켜진다.

테스트 계획 5번: "잠금 하나라도 없으면 live 진입 실패"
"""

import pytest

from quant_platform.modes import (
    LIVE_ENV_VALUE,
    LIVE_ENV_VAR,
    ExecutionMode,
    resolve_execution_mode,
)

UNIVERSE = "AAPL+9"
AMOUNT = "100000USD"
CORRECT_PROMPT = f"LIVE {UNIVERSE} {AMOUNT}"


def _resolve(*, enabled, env, answer):
    return resolve_execution_mode(
        "live",
        live_trading_enabled=enabled,
        universe_summary=UNIVERSE,
        amount_summary=AMOUNT,
        env=env,
        prompt_fn=lambda _msg: answer,
    )


def test_default_mode_is_backtest():
    r = resolve_execution_mode("backtest", False, UNIVERSE, AMOUNT, env={})
    assert r.mode is ExecutionMode.BACKTEST
    assert not r.demoted


def test_live_without_config_flag_demotes_to_paper():
    r = _resolve(enabled=False, env={LIVE_ENV_VAR: LIVE_ENV_VALUE}, answer=CORRECT_PROMPT)
    assert r.mode is ExecutionMode.PAPER
    assert r.demoted and r.live_unlock is None


def test_live_without_env_var_demotes_to_paper():
    r = _resolve(enabled=True, env={}, answer=CORRECT_PROMPT)
    assert r.mode is ExecutionMode.PAPER
    assert r.demoted and r.live_unlock is None


def test_live_with_wrong_env_value_demotes_to_paper():
    r = _resolve(enabled=True, env={LIVE_ENV_VAR: "yes"}, answer=CORRECT_PROMPT)
    assert r.mode is ExecutionMode.PAPER


def test_live_with_wrong_runtime_answer_demotes_to_paper():
    r = _resolve(enabled=True, env={LIVE_ENV_VAR: LIVE_ENV_VALUE}, answer="LIVE wrong")
    assert r.mode is ExecutionMode.PAPER
    assert r.demoted and r.live_unlock is None


def test_live_with_all_three_locks_passes():
    r = _resolve(enabled=True, env={LIVE_ENV_VAR: LIVE_ENV_VALUE}, answer=CORRECT_PROMPT)
    assert r.mode is ExecutionMode.LIVE
    assert not r.demoted
    assert r.live_unlock is not None


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        resolve_execution_mode("yolo", False, UNIVERSE, AMOUNT, env={})
