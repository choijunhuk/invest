"""테스트 계획 1번: 전 피처 + 전 전략의 lookahead 부재 검증 (하드 제약 C-7).

FEATURE_REGISTRY에 등록된 모든 피처와 baseline 전략의 generate_signals가
"미래 구간을 잘라도 과거 값이 변하지 않는다"는 계약을 지키는지 확인한다.
새 피처/전략을 추가하면 이 테스트가 자동으로 검사 범위에 포함한다.
"""

import pandas as pd
import pytest

from quant_platform.features.core import FEATURE_REGISTRY
from quant_platform.features.leakage import assert_no_lookahead
from quant_platform.strategies.baselines import default_baselines


@pytest.mark.parametrize("name", list(FEATURE_REGISTRY))
def test_feature_has_no_lookahead(name, ohlcv):
    assert_no_lookahead(FEATURE_REGISTRY[name], ohlcv, name=name)


@pytest.mark.parametrize("strategy", default_baselines(), ids=lambda s: s.name)
def test_strategy_signals_have_no_lookahead(strategy, ohlcv):
    assert_no_lookahead(strategy.generate_signals, ohlcv, name=strategy.name)


def test_leakage_detector_catches_lookahead(ohlcv):
    """검증기 자체가 제대로 작동하는지: 일부러 미래를 참조하는 피처는 잡혀야 한다."""

    def leaky_feature(df: pd.DataFrame) -> pd.Series:
        # 미래 5일 수익률 — 명백한 lookahead
        return df["adj_close"].shift(-5) / df["adj_close"] - 1

    with pytest.raises(AssertionError, match="lookahead"):
        assert_no_lookahead(leaky_feature, ohlcv, name="leaky")


def test_centered_rolling_is_caught(ohlcv):
    """center=True rolling(흔한 실수)도 잡혀야 한다."""

    def centered_ma(df: pd.DataFrame) -> pd.Series:
        return df["adj_close"].rolling(20, center=True).mean()

    with pytest.raises(AssertionError, match="lookahead"):
        assert_no_lookahead(centered_ma, ohlcv, name="centered_ma")
