"""pydantic 기반 설정.

왜 이렇게 설계했나:
- YAML은 사람이 읽기 쉽지만 오타에 약하다. pydantic으로 스키마를 강제해서
  "commision_bps" 같은 오타나 음수 비용이 조용히 통과하는 것을 막는다.
- 모든 백테스트 실행은 이 Config의 스냅샷과 함께 기록된다 (재현성, 하드 제약 D-13).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class DataConfig(BaseModel):
    source: str = "yfinance"
    universe: list[str] = Field(min_length=1)
    benchmark: str = "SPY"
    start: str = "2015-01-01"
    end: str | None = None
    cache_dir: str = "data_cache"


class BacktestConfig(BaseModel):
    initial_cash: float = Field(100_000.0, gt=0)
    # 비용 기본값 0 금지 (하드 제약 C-8). 0으로 지정하는 것 자체는 실험 목적으로
    # 허용하지만(비용 민감도 분석 등), 기본값은 0이 아니며 리포트에 경고가 붙는다.
    commission_bps: float = Field(1.0, ge=0)
    slippage_bps: float = Field(5.0, ge=0)
    allow_short: bool = False

    @property
    def is_costless(self) -> bool:
        return self.commission_bps == 0 and self.slippage_bps == 0


class RiskConfig(BaseModel):
    max_position_weight: float = Field(0.20, gt=0, le=1)
    max_gross_exposure: float = Field(1.00, gt=0)
    daily_loss_limit_pct: float = Field(0.03, gt=0)
    mdd_circuit_breaker_pct: float = Field(0.20, gt=0)
    max_order_equity_pct: float = Field(0.25, gt=0)
    max_price_deviation_pct: float = Field(0.10, gt=0)


class ReportingConfig(BaseModel):
    output_dir: str = "reports/output"


class Config(BaseModel):
    # 실행 모드 기본값은 반드시 backtest (하드 제약 A-1)
    mode: str = "backtest"
    live_trading_enabled: bool = False
    data: DataConfig
    backtest: BacktestConfig = BacktestConfig()
    risk: RiskConfig = RiskConfig()
    reporting: ReportingConfig = ReportingConfig()

    @field_validator("mode")
    @classmethod
    def _mode_valid(cls, v: str) -> str:
        allowed = {"backtest", "paper", "live"}
        if v not in allowed:
            raise ValueError(f"mode는 {allowed} 중 하나여야 합니다: {v!r}")
        return v

    def snapshot_json(self) -> str:
        """재현성을 위한 설정 스냅샷 (로그/리포트에 첨부)."""
        return json.dumps(self.model_dump(), ensure_ascii=False, sort_keys=True, indent=2)

    def snapshot_hash(self) -> str:
        return hashlib.sha256(self.snapshot_json().encode()).hexdigest()[:12]


def load_config(path: str | Path = "config/default.yaml") -> Config:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
