"""자율형 퀀트 자동매매 연구 플랫폼.

핵심 가치: 정직한 백테스트.
- 미래 데이터 누수 금지 (features.leakage 테스트로 강제)
- 비용 없는 백테스트 금지 (backtest.costs 기본 적용)
- 모든 주문은 RiskManager를 통과 (risk.manager의 ApprovedOrder 타입으로 강제)
- live 모드는 3중 잠금 (modes.resolve_execution_mode)
"""

__version__ = "0.1.0"
