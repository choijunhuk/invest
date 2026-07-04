"""브로커 어댑터 (Phase 5 — 인터페이스 + dry-run까지만).

계층 구조 (하드 제약 A-4):
- BrokerAdapter: 공통 인터페이스. submit은 **ApprovedOrder만** 받는다.
- DryRunBroker: 주문을 로그에 남기고 가상 체결하는 모의 구현.
  paper 모드와 향후 브로커 모의투자 API(Alpaca paper 등) 검증에 쓴다.
- AlpacaLiveBroker: 실계좌 어댑터의 골격. 생성에 LiveUnlock(3중 잠금 증명)이
  필요하고, LiveUnlock은 resolve_execution_mode 밖에서 생성이 불가능하므로
  기본 상태에서는 이 클래스에 도달할 수 없다 — tests/test_broker.py가 증명.
  실제 주문 전송(_transmit)은 API 키가 환경변수에 없으면 즉시 실패하며,
  이 프로젝트 범위에서는 호출되는 경로를 만들지 않는다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from quant_platform.modes import LiveUnlock
from quant_platform.risk.manager import ApprovedOrder, Side
from quant_platform.utils.logging import get_logger

logger = get_logger()


@dataclass(frozen=True)
class BrokerOrderResult:
    order_id: str
    status: str          # accepted | filled | rejected
    detail: str = ""


@runtime_checkable
class BrokerAdapter(Protocol):
    def submit(self, approved: ApprovedOrder) -> BrokerOrderResult: ...
    def cancel(self, order_id: str) -> bool: ...
    def get_positions(self) -> dict[str, float]: ...
    def get_balance(self) -> float: ...


class DryRunBroker:
    """모의 브로커: 주문을 기록하고 즉시 체결된 것으로 처리한다."""

    def __init__(self, initial_cash: float = 100_000.0):
        self._cash = initial_cash
        self._positions: dict[str, float] = {}
        self._seq = 0
        self.submitted: list[BrokerOrderResult] = []

    def submit(self, approved: ApprovedOrder) -> BrokerOrderResult:
        if not isinstance(approved, ApprovedOrder):
            raise TypeError("브로커는 ApprovedOrder만 받습니다 (하드 제약 B-5)")
        o = approved.order
        self._seq += 1
        oid = f"dryrun-{self._seq}"
        notional = o.qty * o.ref_price
        if o.side is Side.BUY:
            self._cash -= notional
            self._positions[o.ticker] = self._positions.get(o.ticker, 0.0) + o.qty
        else:
            self._cash += notional
            self._positions[o.ticker] = self._positions.get(o.ticker, 0.0) - o.qty
            if abs(self._positions[o.ticker]) < 1e-9:
                self._positions.pop(o.ticker)
        result = BrokerOrderResult(oid, "filled", f"dry-run @ {o.ref_price}")
        self.submitted.append(result)
        logger.info("DRY-RUN 주문", order_id=oid, ticker=o.ticker,
                    side=o.side.value, qty=o.qty, price=o.ref_price)
        return result

    def cancel(self, order_id: str) -> bool:
        return False  # 즉시 체결 모델이라 취소 대상이 없다

    def get_positions(self) -> dict[str, float]:
        return dict(self._positions)

    def get_balance(self) -> float:
        return self._cash


class AlpacaLiveBroker:
    """실계좌 어댑터 골격. 기본 상태에서는 도달 불가능하다.

    도달하려면: (1) LiveUnlock — 3중 잠금 통과로만 발급,
    (2) 환경변수 ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY.
    이 프로젝트 범위에서 _transmit을 호출하는 상위 경로는 존재하지 않는다.
    API 키를 코드에 하드코딩하는 것은 금지 (하드 제약 A-3).
    """

    ENDPOINT = "https://api.alpaca.markets"  # 실계좌 (paper는 paper-api.*)

    def __init__(self, unlock: LiveUnlock):
        if not isinstance(unlock, LiveUnlock):
            raise PermissionError("LiveUnlock(3중 잠금 증명) 없이 실계좌 "
                                  "어댑터를 생성할 수 없습니다")
        self._unlock = unlock
        key = os.environ.get("ALPACA_API_KEY_ID")
        secret = os.environ.get("ALPACA_API_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY "
                               "환경변수가 필요합니다 (코드 하드코딩 금지)")
        self._key, self._secret = key, secret

    def submit(self, approved: ApprovedOrder) -> BrokerOrderResult:
        if not isinstance(approved, ApprovedOrder):
            raise TypeError("브로커는 ApprovedOrder만 받습니다")
        return self._transmit(approved)

    def _transmit(self, approved: ApprovedOrder) -> BrokerOrderResult:
        # 실제 전송 코드는 여기 놓인다 (POST {ENDPOINT}/v2/orders).
        # 프로젝트 범위(설계 + dry-run)에 따라 전송은 구현하지 않는다 —
        # 어떤 상위 경로도 이 메서드에 도달하지 않음을 테스트가 보장한다.
        raise NotImplementedError(
            "실계좌 주문 전송은 이 프로젝트 범위 밖입니다 (하드 제약 A-4). "
            "구현 전 사용자 승인 + 3중 잠금 재검토가 필요합니다."
        )

    def cancel(self, order_id: str) -> bool:
        raise NotImplementedError

    def get_positions(self) -> dict[str, float]:
        raise NotImplementedError

    def get_balance(self) -> float:
        raise NotImplementedError


def create_broker(resolution, initial_cash: float = 100_000.0) -> BrokerAdapter:
    """ModeResolution → 브로커 어댑터.

    live 3중 잠금을 통과한 경우에만 AlpacaLiveBroker를 시도하고,
    그 외에는 전부 DryRunBroker다. 이 함수가 브로커 선택의 유일한 경로여야
    잠금이 의미를 가진다.
    """
    from quant_platform.modes import ExecutionMode

    if resolution.mode is ExecutionMode.LIVE and resolution.live_unlock is not None:
        logger.warning("실계좌 브로커 생성 시도 — 3중 잠금 통과 상태")
        return AlpacaLiveBroker(resolution.live_unlock)
    return DryRunBroker(initial_cash)
