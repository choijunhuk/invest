"""데이터 수집 + parquet 캐시.

- 원본 응답은 티커별 parquet으로 캐싱해 API 호출을 최소화한다.
- 캐시 파일에는 수집일(fetched_at)을 함께 기록한다 (데이터 버전).
- 로드 시 자동으로 검증기를 돌리고, 문제가 있으면 경고 로그를 남긴다.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from quant_platform.data.schema import MarketData, normalize_ohlcv
from quant_platform.data.validation import validate_ohlcv
from quant_platform.utils.logging import get_logger

logger = get_logger()


def _cache_path(cache_dir: Path, ticker: str, start: str, end: str) -> Path:
    safe = ticker.replace("/", "_")
    return cache_dir / f"{safe}_{start}_{end}.parquet"


def fetch_ohlcv(ticker: str, start: str, end: str | None,
                cache_dir: str | Path = "data_cache",
                force_refresh: bool = False,
                source: str = "yfinance") -> pd.DataFrame:
    """단일 티커 일봉을 가져온다. 캐시 우선, 없으면 소스에서 조회.

    source="synthetic"이면 시드 고정 합성 데이터를 생성한다 —
    네트워크 없는 환경에서 파이프라인을 돌리기 위한 데모 용도.
    """
    if source == "synthetic":
        from quant_platform.data.synthetic import generate_ohlcv
        return generate_ohlcv(ticker, start, end)

    end = end or date.today().isoformat()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, ticker, start, end)

    if path.exists() and not force_refresh:
        df = pd.read_parquet(path)
        logger.debug("캐시 히트", ticker=ticker, path=str(path))
        return df

    import yfinance as yf  # 임포트 지연: 테스트는 네트워크 없이 돌아야 한다

    logger.info("yfinance 다운로드", ticker=ticker, start=start, end=end)
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True,
                      progress=False, multi_level_index=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"{ticker}: 데이터를 받지 못했습니다 (네트워크/티커 확인)")
    df = normalize_ohlcv(raw)
    df.attrs["fetched_at"] = datetime.now().isoformat()

    df.to_parquet(path)
    meta = {"ticker": ticker, "fetched_at": df.attrs["fetched_at"],
            "rows": len(df), "start": start, "end": end}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return df


def load_universe(tickers: list[str], start: str, end: str | None,
                  cache_dir: str | Path = "data_cache",
                  source: str = "yfinance") -> MarketData:
    """유니버스 전체를 로드하고 검증한다."""
    frames: dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = fetch_ohlcv(t, start, end, cache_dir, source=source)
        result = validate_ohlcv(df, t)
        if not result.ok:
            logger.warning("데이터 검증 경고", ticker=t, issues=result.issues)
        frames[t] = df
    md = MarketData(frames)
    logger.info("유니버스 로드 완료", tickers=len(frames),
                dates=len(md.dates),
                first=str(md.dates[0].date()) if len(md.dates) else None,
                last=str(md.dates[-1].date()) if len(md.dates) else None)
    return md
