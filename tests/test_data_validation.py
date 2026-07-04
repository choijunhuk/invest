"""테스트 계획 6번: 데이터 검증기가 이상치를 잡는지."""

import pandas as pd

from quant_platform.data.validation import validate_ohlcv
from conftest import make_ohlcv


def test_clean_data_passes():
    assert validate_ohlcv(make_ohlcv(), "OK").ok


def test_negative_price_detected():
    df = make_ohlcv()
    df.iloc[10, df.columns.get_loc("close")] = -5.0
    issues = validate_ohlcv(df, "BAD").issues
    assert any("0 이하 가격" in s for s in issues)


def test_high_lower_than_low_detected():
    df = make_ohlcv()
    df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["low"] - 1
    issues = validate_ohlcv(df, "BAD").issues
    assert any("high < low" in s for s in issues)


def test_duplicate_dates_detected():
    df = make_ohlcv()
    dup = pd.concat([df, df.iloc[[3]]]).sort_index()
    issues = validate_ohlcv(dup, "BAD").issues
    assert any("중복 날짜" in s for s in issues)


def test_missing_values_detected():
    df = make_ohlcv()
    df.iloc[7, df.columns.get_loc("close")] = None
    issues = validate_ohlcv(df, "BAD").issues
    assert any("결측치" in s for s in issues)


def test_split_like_jump_detected():
    df = make_ohlcv()
    df.iloc[50:, df.columns.get_loc("close")] *= 2.5  # 분할 미수정 흉내
    issues = validate_ohlcv(df, "BAD").issues
    assert any("점프" in s for s in issues)
