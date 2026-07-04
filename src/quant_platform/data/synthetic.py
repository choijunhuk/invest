"""합성 OHLCV 데이터 소스.

용도:
- 네트워크가 막힌 환경에서 파이프라인 전체(데이터→전략→리스크→리포트)를
  실행/시연하기 위한 것. **실제 시장 성과 검증용이 아니다.**
- 시드 고정 기하 브라운 운동이라 같은 설정 → 같은 데이터 (결정론).
- 이 소스로 만든 리포트에는 자동으로 "합성 데이터" 경고가 붙는다.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from quant_platform.data.schema import normalize_ohlcv


def _seed_for(ticker: str) -> int:
    return int(hashlib.sha256(ticker.encode()).hexdigest()[:8], 16)


def generate_ohlcv(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    end = end or pd.Timestamp.today().date().isoformat()
    dates = pd.bdate_range(start, end)
    n = len(dates)
    rng = np.random.default_rng(_seed_for(ticker))

    # 티커별로 조금씩 다른 드리프트/변동성 (연 4~12% 드리프트, 15~35% 변동성)
    drift = rng.uniform(0.04, 0.12) / 252
    vol = rng.uniform(0.15, 0.35) / np.sqrt(252)
    start_price = rng.uniform(30, 500)

    rets = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = close * (1 + rng.normal(0, vol * 0.3, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol * 0.4, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol * 0.4, n)))
    volume = rng.integers(500_000, 20_000_000, n)

    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "adj_close": close, "volume": volume}, index=dates)
    return normalize_ohlcv(df)
