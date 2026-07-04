"""전략 공통 인터페이스.

설계 의도:
- 전략은 "데이터 → 목표 포지션 시계열"의 순수 함수에 가깝게 유지한다.
  주문 생성/체결/리스크는 전부 전략 밖(엔진 + RiskManager)에서 처리하므로,
  같은 전략 코드가 백테스트·페이퍼·실거래에서 그대로 재사용된다.
- generate_signals의 계약: 반환 Series의 t 시점 값은 t 시점까지의 데이터만
  사용한다 (피처와 동일한 no-lookahead 계약, tests/test_leakage.py가 검증).
- 시그널 의미: 1=롱, 0=현금, -1=숏. 체결은 항상 "다음 봉 시가"에서
  엔진이 수행하므로 전략은 체결 시점을 신경 쓸 필요가 없다.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class Strategy(Protocol):
    name: str

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """표준 OHLCV DataFrame → 목표 포지션(-1/0/1) Series."""
        ...

    def params(self) -> dict:
        """리포트/재현성을 위한 파라미터 스냅샷."""
        ...
