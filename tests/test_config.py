"""설정 로더 검증: 기본 모드는 backtest, 잘못된 값은 즉시 실패."""

import pytest
from pydantic import ValidationError

from quant_platform.utils.config import Config, load_config


def test_default_yaml_loads_with_backtest_mode():
    cfg = load_config("config/default.yaml")
    assert cfg.mode == "backtest"          # 하드 제약 A-1
    assert cfg.live_trading_enabled is False
    # 비용 기본값 0 금지 (하드 제약 C-8)
    assert cfg.backtest.commission_bps > 0 or cfg.backtest.slippage_bps > 0


def test_invalid_mode_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"mode": "hft", "data": {"universe": ["AAPL"]}})


def test_snapshot_is_deterministic():
    cfg = load_config("config/default.yaml")
    assert cfg.snapshot_hash() == cfg.snapshot_hash()
