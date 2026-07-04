"""실행 모드와 live 3중 잠금 (하드 제약 A).

설계 의도:
- 기본값은 언제나 BACKTEST. live는 "명시적으로 세 번" 확인해야만 켜진다.
- 잠금이 하나라도 빠지면 경고 로그를 남기고 PAPER로 강등한다 (종료보다 강등을
  선택한 이유: 스케줄 실행 중 환경변수 누락 같은 실수로 프로세스가 죽어버리면
  페이퍼 기록마저 끊기기 때문. DECISIONS.md 참고).
- 이 함수를 우회해서 ExecutionMode.LIVE를 직접 쓰는 코드 경로를 만들지 말 것.
  live 어댑터는 이 함수가 돌려준 LiveUnlock 증명 객체를 요구한다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from quant_platform.utils.logging import get_logger

logger = get_logger()

# 환경변수 잠금 (하드 제약 A-2). 이 문자열은 절대 코드에서 자동 주입하지 않는다.
LIVE_ENV_VAR = "CONFIRM_LIVE_TRADING"
LIVE_ENV_VALUE = "YES_I_UNDERSTAND_THE_RISK"


class ExecutionMode(str, Enum):
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


# LiveUnlock 발급 토큰 — ApprovedOrder와 같은 패턴. 모듈 밖에서 참조 금지.
_UNLOCK_TOKEN = object()


@dataclass(frozen=True)
class LiveUnlock:
    """3중 잠금을 모두 통과했다는 증명. resolve_execution_mode만 발급할 수 있다.

    직접 생성하면 PermissionError — 실거래 어댑터가 이 객체를 요구하므로,
    잠금을 우회해 live 경로에 도달하는 것은 코드 구조상 불가능하다.
    """

    confirmed_universe: str
    confirmed_amount: str
    _token: object = None

    def __post_init__(self):
        if self._token is not _UNLOCK_TOKEN:
            raise PermissionError(
                "LiveUnlock은 resolve_execution_mode의 3중 잠금 통과로만 "
                "발급됩니다. live 잠금을 우회하려는 코드 경로입니다."
            )


@dataclass(frozen=True)
class ModeResolution:
    mode: ExecutionMode
    demoted: bool                 # live 요청이 잠금 미충족으로 강등됐는가
    reasons: tuple[str, ...]      # 강등/거부 사유 (감사 로그용)
    live_unlock: LiveUnlock | None = None


def resolve_execution_mode(
    requested_mode: str,
    live_trading_enabled: bool,
    universe_summary: str,
    amount_summary: str,
    *,
    env: dict[str, str] | None = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> ModeResolution:
    """요청 모드를 검증하고 최종 실행 모드를 결정한다.

    live가 되려면 셋 다 필요하다:
      1. config: live_trading_enabled=true
      2. 환경변수: CONFIRM_LIVE_TRADING=YES_I_UNDERSTAND_THE_RISK
      3. 런타임 프롬프트: 사용자가 유니버스/금액 확인 문자열을 직접 입력

    prompt_fn을 주입받는 이유: 테스트에서 input()을 흉내 낼 수 있어야
    "잠금 하나라도 없으면 live 진입 실패"를 자동 테스트로 증명할 수 있다.
    """
    env = env if env is not None else dict(os.environ)
    mode = ExecutionMode(requested_mode)

    if mode is not ExecutionMode.LIVE:
        return ModeResolution(mode=mode, demoted=False, reasons=())

    reasons: list[str] = []
    if not live_trading_enabled:
        reasons.append("config의 live_trading_enabled가 true가 아님")
    if env.get(LIVE_ENV_VAR) != LIVE_ENV_VALUE:
        reasons.append(f"환경변수 {LIVE_ENV_VAR}가 설정되지 않았거나 값이 다름")

    unlock: LiveUnlock | None = None
    if not reasons:
        # 앞의 두 잠금이 풀린 경우에만 런타임 확인을 요구한다.
        if prompt_fn is None:
            prompt_fn = input  # pragma: no cover - 실사용 경로
        expected = f"LIVE {universe_summary} {amount_summary}"
        answer = prompt_fn(
            f"실거래를 시작하려면 다음 문자열을 정확히 입력하세요: {expected!r}\n> "
        )
        if answer.strip() != expected:
            reasons.append("런타임 확인 문자열 불일치")
        else:
            unlock = LiveUnlock(confirmed_universe=universe_summary,
                                confirmed_amount=amount_summary,
                                _token=_UNLOCK_TOKEN)

    if reasons:
        logger.warning("live 모드 잠금 미충족 → paper 모드로 강등",
                       reasons=reasons)
        return ModeResolution(mode=ExecutionMode.PAPER, demoted=True,
                              reasons=tuple(reasons))

    logger.warning("⚠️ LIVE 모드 3중 잠금 통과 — 실거래가 활성화되었습니다",
                   universe=universe_summary, amount=amount_summary)
    return ModeResolution(mode=ExecutionMode.LIVE, demoted=False,
                          reasons=(), live_unlock=unlock)
