"""구조화 로깅 설정 (loguru).

왜 loguru인가: 표준 logging보다 설정이 짧아 초보자가 읽기 쉽고,
serialize=True로 JSON 구조화 로그를 파일에 남길 수 있다.
모든 주문 승인/거부, 백테스트 실행은 이 로거를 통해 기록된다 (하드 제약 D-13).
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

_configured = False


def setup_logging(log_dir: str | Path = "logs", level: str = "INFO") -> None:
    """콘솔(사람용) + JSON 파일(기계/감사용) 이중 싱크."""
    global _configured
    if _configured:
        return
    logger.remove()
    logger.add(sys.stderr, level=level,
               format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message} {extra}")
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger.add(Path(log_dir) / "platform_{time:YYYYMMDD}.jsonl",
               level="DEBUG", serialize=True, rotation="50 MB")
    _configured = True


def get_logger():
    return logger
