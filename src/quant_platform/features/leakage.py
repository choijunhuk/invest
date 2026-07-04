"""미래 데이터 누수(lookahead) 검증 유틸 (하드 제약 C-7).

원리: 피처가 t 시점까지의 데이터만 쓴다면, t 이후 데이터를 잘라내고
다시 계산해도 t까지의 값은 완전히 동일해야 한다.
전체 계산 결과와 절단 후 계산 결과를 여러 절단점에서 비교한다.

이 유틸은 피처뿐 아니라 전략의 generate_signals에도 동일하게 적용된다
(시그널도 결국 데이터 → 시계열 함수이므로 계약이 같다).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def assert_no_lookahead(
    fn: Callable[[pd.DataFrame], pd.Series],
    df: pd.DataFrame,
    cutoffs: list[int] | None = None,
    name: str = "feature",
) -> None:
    """미래 구간을 잘라도 과거 값이 변하지 않는지 확인. 위반 시 AssertionError."""
    full = fn(df)
    n = len(df)
    cutoffs = cutoffs or [n // 4, n // 2, (3 * n) // 4, n - 1]

    for cut in cutoffs:
        truncated = fn(df.iloc[:cut])
        a = full.iloc[:cut].to_numpy(dtype=float)
        b = truncated.to_numpy(dtype=float)
        # NaN 위치까지 동일해야 한다 (warm-up 구간 포함)
        same = np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
        if not same.all():
            bad = int(np.argmin(same))
            raise AssertionError(
                f"[{name}] lookahead 감지: 절단점 {cut}에서 인덱스 {bad}의 값이 "
                f"전체계산={a[bad]!r} vs 절단계산={b[bad]!r}로 달라짐. "
                f"이 피처는 미래 데이터를 참조하고 있다."
            )
