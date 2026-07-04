"""ML 방향 예측 전략 (Phase 3).

핵심 설계 — "ML도 baseline과 똑같은 규율을 따른다":
- Strategy 인터페이스 그대로 구현 → 같은 엔진·리스크·비용으로 비교된다.
- generate_signals 안에서 **롤링 재학습**을 한다. t 시점 시그널은
  t 이전 데이터로 학습된 모델 + t 시점까지의 피처만 사용하므로,
  equity 곡선 전체가 사실상 out-of-sample이다.
- 라벨 누수 차단(purge): 시점 s의 라벨은 s+horizon 수익률 방향이다.
  인덱스 i에서 재학습할 때 학습 행은 s + horizon <= i 인 행으로 제한한다 —
  라벨이 참조하는 미래가 학습 시점 기준 전부 과거인 행만 쓴다.
- 무작위 셔플 분할은 없다 (하드 제약, ML 실험 설계).
- 이 전략도 tests/test_ml.py의 no-lookahead 테스트를 통과해야 한다.
  (미래 구간을 잘라도 과거 시그널이 변하지 않음 = 학습 포함 전 과정 무누수)

타깃 정의 (docs/DECISIONS.md):
- horizon일 뒤 수정종가 수익률이 0보다 크면 1, 아니면 0인 이진 분류.
- 예측 확률이 threshold를 넘으면 롱(1), 아니면 현금(0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_platform.features.core import FEATURE_REGISTRY
from quant_platform.utils.logging import get_logger

logger = get_logger()


def build_feature_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """FEATURE_REGISTRY 전체를 (date × feature) 행렬로. 전 피처가 누수 검증 대상."""
    return pd.DataFrame({name: fn(data) for name, fn in FEATURE_REGISTRY.items()},
                        index=data.index)


class MLDirectionStrategy:
    """sklearn 분류기를 롤링 재학습하는 방향 예측 전략."""

    def __init__(self, model_factory, name: str, horizon: int = 5,
                 threshold: float = 0.55, retrain_every: int = 63,
                 min_train: int = 252):
        """
        model_factory: 호출할 때마다 '새' sklearn 분류기를 돌려주는 함수.
                       (재학습 시 이전 학습 상태가 남지 않도록)
        horizon:       라벨 수익률 기간 (일). purge 간격이기도 하다.
        threshold:     롱 진입 예측 확률 문턱.
        retrain_every: 재학습 주기 (거래일). 63 ≈ 분기.
        min_train:     최초 학습에 필요한 최소 행 수.
        """
        self.model_factory = model_factory
        self.name = name
        self.horizon = horizon
        self.threshold = threshold
        self.retrain_every = retrain_every
        self.min_train = min_train

    def params(self) -> dict:
        return {"horizon": self.horizon, "threshold": self.threshold,
                "retrain_every": self.retrain_every, "min_train": self.min_train}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        n = len(data)
        X = build_feature_matrix(data)
        # 라벨: horizon일 뒤 수익률 방향. 시리즈 자체는 미래를 참조하지만,
        # 학습에 쓰는 행은 항상 '라벨이 확정된 과거 행'으로 제한된다 (아래 purge).
        fwd = data["adj_close"].pct_change(self.horizon).shift(-self.horizon)
        y = (fwd > 0).astype(int)

        feat_ok = X.notna().all(axis=1).to_numpy()
        label_ok = fwd.notna().to_numpy()
        Xv = X.to_numpy(dtype=float)

        signals = np.zeros(n)
        model = None

        # 재학습 시점: min_train부터 retrain_every 간격의 고정 스케줄.
        # (행 인덱스 기준 결정론 — 미래를 잘라도 과거 스케줄이 안 변한다)
        i = self.min_train
        while i < n:
            # purge: s + horizon <= i 인 행만 학습 (라벨 미래분이 전부 과거)
            cutoff = i - self.horizon
            mask = feat_ok.copy()
            mask[cutoff:] = False
            mask &= label_ok
            if mask.sum() >= 50:  # 최소 표본
                model = self.model_factory()
                model.fit(Xv[mask], y.to_numpy()[mask])

            # 다음 재학습 전까지 블록 예측 (블록 내 각 행의 피처는 그 행까지의
            # 데이터만 사용 — 피처 무누수는 FEATURE_REGISTRY 테스트가 보장)
            j = min(i + self.retrain_every, n)
            if model is not None:
                block = np.arange(i, j)[feat_ok[i:j]]
                if len(block):
                    proba = model.predict_proba(Xv[block])[:, 1]
                    signals[block] = (proba > self.threshold).astype(float)
            i = j

        return pd.Series(signals, index=data.index)


# ---- 기본 모델 3종 (ML 실험 설계: sklearn 계열부터) ----------------------

def make_logreg_strategy(**kw) -> MLDirectionStrategy:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return MLDirectionStrategy(
        lambda: make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, random_state=0)),
        name="ml_logreg", **kw)


def make_random_forest_strategy(**kw) -> MLDirectionStrategy:
    from sklearn.ensemble import RandomForestClassifier

    return MLDirectionStrategy(
        lambda: RandomForestClassifier(n_estimators=100, max_depth=5,
                                       min_samples_leaf=20, random_state=0,
                                       n_jobs=-1),
        name="ml_random_forest", **kw)


def make_gradient_boosting_strategy(**kw) -> MLDirectionStrategy:
    from sklearn.ensemble import HistGradientBoostingClassifier

    return MLDirectionStrategy(
        lambda: HistGradientBoostingClassifier(max_iter=100, max_depth=3,
                                               random_state=0),
        name="ml_gradient_boosting", **kw)


def default_ml_strategies() -> list[MLDirectionStrategy]:
    return [make_logreg_strategy(), make_random_forest_strategy(),
            make_gradient_boosting_strategy()]
