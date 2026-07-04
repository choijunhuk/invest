# 자율형 퀀트 자동매매 연구 플랫폼

주가 예측 모델 하나가 아니라, **데이터 수집 → 피처 → 전략 → 백테스트 →
리스크 관리 → 페이퍼 트레이딩 → (미래의) 실거래**까지 확장 가능한 리서치
플랫폼이다. 핵심 가치는 **정직한 백테스트**: 화려한 모델보다 재현 가능하고
편향 없는 검증 파이프라인이 우선이다.

## 안전장치 요약 (하드 제약)

| 제약 | 구현 | 증명 테스트 |
|---|---|---|
| live 모드 3중 잠금 | config + 환경변수 + 런타임 확인 (`modes.py`) | `test_modes.py` |
| 모든 주문 RiskManager 통과 | 실행기는 위조 불가능한 `ApprovedOrder`만 수령 | `test_risk_bypass.py` |
| 미래 데이터 누수 금지 | 다음 봉 시가 체결 + 전 피처/전략 lookahead 자동 검증 | `test_leakage.py` |
| 비용 없는 백테스트 금지 | 수수료+슬리피지 기본 적용, 0이면 리포트 경고 | `test_engine.py` |
| 과최적화 방지 | walk-forward, 전 조합 분포 공개, IS→OOS 열화 진단 | `test_walkforward.py` |
| 실계좌 경로 기본 도달 불가 | `LiveUnlock` 위조 불가 + 전송 코드 미구현 | `test_broker.py` |

## 빠른 시작

```bash
uv sync                                                  # 의존성 설치
uv run pytest                                            # 전체 테스트 (78개)
uv run python scripts/run_baselines.py                   # baseline 5종 + 오버레이 변형 3종 비교 (yfinance)
uv run python scripts/run_baselines.py config/synthetic_demo.yaml   # 합성 데이터 데모 (네트워크 불필요)
uv run python scripts/run_walkforward.py config/synthetic_demo.yaml # walk-forward 파라미터 탐색
uv run python scripts/run_paper.py config/paper.yaml     # 페이퍼 트레이딩 일일 사이클 (실데이터)
uv run python scripts/run_ml_experiment.py config/synthetic_demo.yaml # ML 3종 vs baseline
uv run python scripts/build_dashboard.py config/paper.yaml # 페이퍼 계좌 웹 대시보드 (HTML)
```

리포트는 `reports/output/`, 페이퍼 계좌 상태는 `state/`에 생성된다.

## 웹으로 보기 (GitHub Pages)

main에 push하면 자동으로 사이트가 갱신된다 (반영까지 1~2분).

- 홈 (이 README): <https://choijunhuk.github.io/invest/>
- **페이퍼 트레이딩 대시보드** (캔들·수익곡선·보유현황):
  <https://choijunhuk.github.io/invest/reports/dashboard.html>
- **최신 실데이터 리포트**:
  <https://choijunhuk.github.io/invest/docs/reports/latest/report.html>
- 최신 walk-forward 리포트:
  <https://choijunhuk.github.io/invest/docs/reports/latest/walkforward_ma/walkforward_report.html>

날짜별 스냅샷은 `docs/reports/` 아래에 보존된다.

## 실데이터 검증 결과 (2015-01 ~ 2026-07)

전체 리포트: `docs/reports/2026-07-04-realdata/` (지표·차트·월별 수익률 포함).

| 전략 | CAGR | MDD | Sharpe | Sharpe 95% CI |
|---|---|---|---|---|
| xs_momentum (상위 5 보유) | 45.6% | -54.3% | 1.23 | 0.70~1.80 |
| ts_momentum | 37.7% | -51.1% | 1.16 | 0.61~1.73 |
| ts_momentum+regime+voltarget | 9.1% | **-13.4%** | 1.10 | 0.49~1.69 |
| ma_crossover | 16.8% | -19.2% | 1.19 | — |
| SPY (벤치마크) | 13.8% | -33.7% | 0.82 | 0.31~1.39 |

정직한 요약:

- 리스크 오버레이(변동성 타게팅+레짐 필터)는 낙폭을 크게 줄이지만 수익도
  크게 줄인다 — Sharpe 기준으로는 raw 모멘텀과 비등하다.
- 횡단면 모멘텀이 지표상 최고지만, "오늘 기준 대형주" 유니버스에서 상대
  승자를 고르는 전략이라 **생존자 편향이 가장 심하게 작용한다**. 절대
  수치를 믿지 말 것.
- 부트스트랩 신뢰구간이 전략 간 크게 겹친다 — 이 유니버스·기간에서 전략
  우열은 통계적으로 확정적이지 않다.
- walk-forward OOS(MA crossover)는 CAGR 19.9%, MDD -15.1%, Sharpe 1.34.

## 구조

```
config/            YAML 설정 (기본 mode: backtest, live는 3중 잠금)
src/quant_platform/
  data/            수집(yfinance/synthetic), 표준 OHLCV 스키마, parquet 캐시, 검증기
  features/        피처 11종 + no-lookahead 검증 유틸 (레지스트리 기반 전수 테스트)
  strategies/      공통 Strategy 인터페이스 + baseline 5종 + ML 3종 + 오버레이(변동성 타게팅, 레짐 필터)
  backtest/        이벤트 루프 엔진, 비용 모델, 지표 (CAGR/MDD/Sharpe/...)
  risk/            RiskManager + ApprovedOrder (우회 불가 관문)
  execution/       시뮬레이터 실행기, 페이퍼 트레이딩, 브로커 어댑터(dry-run)
  research/        walk-forward 파라미터 탐색
  reporting/       markdown+차트 비교/과최적화 리포트
tests/             78개 테스트 (누수/우회/비용/결정론/잠금/검증기/동등성)
docs/              DECISIONS.md (모든 설계 결정과 근거), DATA_LIMITATIONS.md
notebooks/         탐색용 (프로덕션 로직 금지)
```

## 실전 운용 (실계좌 연동 없이 굴리는 법)

이 플랫폼은 실계좌에 주문을 **전송하지 않는다** (하드 제약 A). 대신 실제
계좌 상태를 시작점으로 넣고 매일 매매 제안을 받아, 실행 여부를 직접 결정한다.

```bash
# 1회: 증권사 앱 잔고 화면을 보고 보유 현황 입력
cp config/my_holdings.example.yaml my_holdings.yaml   # 편집 (달러 예수금/보유/평단)
uv run python scripts/init_account.py my_holdings.yaml

# 매 거래일 (한국 시간 아침, 미국 장 마감 후):
uv run python scripts/run_paper.py config/paper.yaml   # 매매 제안 + 리포트
uv run python scripts/build_dashboard.py config/paper.yaml   # 대시보드 갱신
```

- 사이클이 낸 체결 내역(`state/reports/paper_YYYY-MM-DD.md`)이 "오늘 낼 주문"
  제안이다. 실제로 낼지는 사용자가 증권사 앱에서 직접 판단·주문한다.
- 미래에셋증권은 개인용 공개 트레이딩 API가 없다. 자동 주문까지 가려면
  API를 제공하는 증권사(한국투자증권 KIS Developers 등)나 Alpaca 페이퍼
  계좌가 필요하다 — `BrokerAdapter` 인터페이스가 그 자리다 (현재 dry-run만).
- 실주문과 시뮬레이션이 어긋나면 (일부만 체결, 다른 가격 등) `my_holdings.yaml`을
  다시 만들어 재초기화하면 된다 (`state/paper_account.json` 삭제 후).

## 체결·비용 가정

- 시그널: t일 종가까지의 데이터 → 체결: **t+1일 시가** (수정주가 기준)
- 비용: 수수료 1bp + 슬리피지 5bp 기본 (config로 조정, 0이면 리포트에 경고)
- 포지션: 종목당 1/N 고정 비중, 정수 주식 수, 기본 롱/현금만

## 알려진 한계

`docs/DATA_LIMITATIONS.md` 참고. 특히 **생존자 편향**: 유니버스가 "현재의"
대형주라서 백테스트 수익률이 상방 편향된다 — 리포트에 경고가 자동 포함되며,
전략 간 상대 비교 중심으로 해석할 것.

## 다음 단계

- 개선 로드맵: `docs/ROADMAP.md` (실데이터 검증·리스크 오버레이 완료 —
  다음은 파라미터 안정성 heatmap과 부트스트랩 신뢰구간).
- Phase 3 (ML): 구현 완료 — 롤링 재학습으로 equity 전체가 OOS. baseline을
  이기지 못하면 그렇게 보고한다 (run_ml_experiment.py가 stdout에 판정 출력).
- 실거래: 인터페이스와 dry-run까지만 구현됨. 실계좌 전송 코드는 의도적으로
  미구현이며(`NotImplementedError`), 구현 자체가 사용자 승인 사항이다.
