from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import time
from typing import Dict

import pandas as pd

from config import BASE_DIR, CONFIG, DataConfig
from indicators import normalize_ohlcv, resample_ohlcv
from logger import get_logger

log = get_logger(__name__)


class MarketDataFeed(ABC):
    @abstractmethod
    def get_closed_candles(self, timeframe: str, bars: int) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def get_tick(self) -> Dict[str, float]:
        raise NotImplementedError

    def get_multi_timeframe(self, bars: int = 1500) -> Dict[str, pd.DataFrame]:
        base = self.get_closed_candles("1m", bars)
        return {tf: (base if tf == "1m" else resample_ohlcv(base, tf)) for tf in CONFIG.timeframes.all}


class YFinanceFeed(MarketDataFeed):
    def __init__(self, config: DataConfig = CONFIG.data):
        self.config = config
        self.symbol = config.market_data_symbol
        self._one_minute_cache: pd.DataFrame | None = None
        self._cache_fetched_at = 0.0
        self._cache_ttl_seconds = 20.0
        try:
            import yfinance as yf
        except ImportError as exc:
            raise RuntimeError("yfinance package is not installed") from exc
        self.yf = yf
        cache_dir = BASE_DIR / ".cache" / "yfinance"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(self.yf, "set_tz_cache_location"):
            self.yf.set_tz_cache_location(str(cache_dir))
        log.info("YFinance feed initialized for %s", self.symbol)

    def get_closed_candles(self, timeframe: str, bars: int) -> pd.DataFrame:
        if timeframe.lower() != "1m":
            base = self.get_closed_candles("1m", bars)
            return resample_ohlcv(base, timeframe).tail(bars)

        cached = self._cached_candles(bars)
        if cached is not None:
            return cached

        period = self._period_for_bars(bars)
        df = self._download_with_retries(period)
        if df is None or df.empty:
            cached = self._cached_candles(bars, allow_stale=True)
            if cached is not None:
                log.warning("Yahoo Finance returned no fresh data for %s; using cached candles.", self.symbol)
                return cached
            raise RuntimeError(
                f"Yahoo Finance returned no market data for {self.symbol}. "
                "This is usually a temporary Yahoo/yfinance response issue; try again later or set MARKET_DATA_SYMBOL to another Yahoo symbol."
            )
        df = self._normalize_yfinance_frame(df)
        self._one_minute_cache = df
        self._cache_fetched_at = time.monotonic()
        return df.tail(bars)

    def _cached_candles(self, bars: int, allow_stale: bool = False) -> pd.DataFrame | None:
        if self._one_minute_cache is None or self._one_minute_cache.empty:
            return None
        age = time.monotonic() - self._cache_fetched_at
        if not allow_stale and age > self._cache_ttl_seconds:
            return None
        return self._one_minute_cache.tail(bars).copy()

    def _download_with_retries(self, period: str) -> pd.DataFrame:
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                df = self.yf.download(
                    self.symbol,
                    period=period,
                    interval="1m",
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                    prepost=True,
                    repair=True,
                )
                if df is not None and not df.empty:
                    return df

                ticker_df = self.yf.Ticker(self.symbol).history(
                    period=period,
                    interval="1m",
                    auto_adjust=False,
                    prepost=True,
                    repair=True,
                )
                if ticker_df is not None and not ticker_df.empty:
                    return ticker_df
            except Exception as exc:
                last_error = exc
                log.warning("Yahoo Finance fetch attempt %s failed for %s: %s", attempt + 1, self.symbol, exc)

            time.sleep(1.0 + attempt)

        if last_error is not None:
            log.warning("Yahoo Finance fetch failed for %s after retries: %s", self.symbol, last_error)
        return pd.DataFrame()

    def _normalize_yfinance_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(col[0]).lower() for col in df.columns]
        else:
            df.columns = [str(col).lower() for col in df.columns]
        if "adj close" in df.columns and "close" not in df.columns:
            df["close"] = df["adj close"]
        if "volume" not in df.columns:
            df["volume"] = 0
        df = df.reset_index().rename(columns={"datetime": "time", "date": "time"})
        time_col = "time" if "time" in df.columns else df.columns[0]
        df = df.rename(columns={time_col: "time"})
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = normalize_ohlcv(df)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if len(df) > 1:
            df = df.iloc[:-1]
        return df

    def get_tick(self) -> Dict[str, float]:
        df = self.get_closed_candles("1m", 2)
        last = float(df["close"].iloc[-1])
        return {
            "bid": last,
            "ask": last,
            "spread": float(CONFIG.backtest_costs.default_spread_points),
            "time": datetime.now(timezone.utc).timestamp(),
        }

    def _period_for_bars(self, bars: int) -> str:
        if bars <= 350:
            return "1d"
        if bars <= 900:
            return "2d"
        if bars <= 1800:
            return "4d"
        return "7d"


def create_feed() -> MarketDataFeed:
    return YFinanceFeed()
