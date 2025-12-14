"""
backfill_hybrid.py
Modular parallel backfill:
- AsyncIO for downloads (I/O bound)
- Process pool for indicator compute (CPU bound)
- Batched async inserts for TimescaleDB
No UI icons; structured logs; environment driven.
"""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Tuple
import time

import pandas as pd
import yfinance as yf

from data.data_layer import db
from data.data_config import (
    get_backfill_cpu_workers,
    get_backfill_db_batch,
    get_backfill_intervals,
    get_symbols,
)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class BackfillConfig:
    symbols: Tuple[str, ...]
    intervals: Tuple[Tuple[str, str], ...]
    db_batch_size: int = 5_000
    cpu_workers: int | None = None  # None -> use all cores


DEFAULT_CONFIG = BackfillConfig(
    symbols=get_symbols(),
    intervals=get_backfill_intervals(),
    db_batch_size=get_backfill_db_batch(),
    cpu_workers=get_backfill_cpu_workers(),
)


# -----------------------------------------------------------------------------
# Async Yahoo downloader
# -----------------------------------------------------------------------------

class AsyncYahooDownloader:
    """Downloads historical data concurrently using AsyncIO + thread executor."""

    async def fetch(self, symbol: str, interval: str, period: str) -> Tuple[str, pd.DataFrame]:
        loop = asyncio.get_event_loop()
        start = time.time()
        df = await loop.run_in_executor(
            None,
            lambda: yf.Ticker(symbol).history(period=period, interval=interval, prepost=True),
        )
        elapsed = time.time() - start
        if df.empty:
            print(f"[download] {symbol:10} {interval:4} {period:5} | empty")
            return symbol, pd.DataFrame()
        cleaned = df.dropna().reset_index()
        print(f"[download] {symbol:10} {interval:4} {period:5} | {len(cleaned):5} rows | {elapsed:5.2f}s")
        return symbol, cleaned

    async def fetch_many(self, symbols: Iterable[str], interval: str, period: str) -> Dict[str, pd.DataFrame]:
        tasks = [self.fetch(sym, interval, period) for sym in symbols]
        results = await asyncio.gather(*tasks)
        return {sym: df for sym, df in results if not df.empty}


# -----------------------------------------------------------------------------
# Indicator computation (CPU bound)
# -----------------------------------------------------------------------------

def _compute_indicators(args: Tuple[str, pd.DataFrame]) -> Tuple[str, List[Dict]]:
    symbol, df = args
    if df.empty:
        return symbol, []

    time_col = "Datetime" if "Datetime" in df.columns else "Date"

    df = df.copy()
    df["returns"] = df["Close"].pct_change()
    df["volatility"] = df["returns"].rolling(window=min(20, len(df))).std()

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=min(14, len(df))).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=min(14, len(df))).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    if len(df) >= 26:
        exp1 = df["Close"].ewm(span=12, adjust=False).mean()
        exp2 = df["Close"].ewm(span=26, adjust=False).mean()
        df["macd"] = exp1 - exp2
    else:
        df["macd"] = 0

    records: List[Dict] = []
    norm_symbol = symbol.replace("-USD", "").upper()
    for _, row in df.iterrows():
        records.append(
            {
                "time": row[time_col],
                "symbol": norm_symbol,
                "price": round(float(row["Close"]), 8),
                "volume": int(row["Volume"]),
                "source": "backfill_hybrid",
            }
        )
    print(f"[compute] {symbol:10} | {len(records):6d} records")
    return symbol, records


class IndicatorComputer:
    """CPU-bound indicator computation using a process pool."""

    def __init__(self, max_workers: int | None = None):
        self.max_workers = max_workers

    def compute_all(self, data: Dict[str, pd.DataFrame]) -> List[Dict]:
        with ProcessPoolExecutor(max_workers=self.max_workers) as pool:
            results = list(pool.map(_compute_indicators, data.items()))

        combined: List[Dict] = []
        for _, records in results:
            combined.extend(records)
        return combined


# -----------------------------------------------------------------------------
# Orchestrator
# -----------------------------------------------------------------------------

class BackfillOrchestrator:
    """Coordinates download -> compute -> DB insert for all timeframes."""

    def __init__(self, config: BackfillConfig = DEFAULT_CONFIG):
        self.config = config
        self.downloader = AsyncYahooDownloader()
        self.computer = IndicatorComputer(max_workers=config.cpu_workers)

    async def run_timeframe(self, interval: str, period: str) -> int:
        print("\n" + "=" * 72)
        print(f"[timeframe] interval={interval} period={period}")
        print("=" * 72)

        t0 = time.time()

        # Phase 1: download
        t1 = time.time()
        data = await self.downloader.fetch_many(self.config.symbols, interval, period)
        dl_elapsed = time.time() - t1
        print(f"[summary] download | symbols={len(data)} | {dl_elapsed:.2f}s")
        if not data:
            return 0

        # Phase 2: compute indicators (process pool via executor)
        loop = asyncio.get_event_loop()
        t2 = time.time()
        records = await loop.run_in_executor(None, self.computer.compute_all, data)
        compute_elapsed = time.time() - t2
        print(f"[summary] compute   | records={len(records):,} | {compute_elapsed:.2f}s")

        # Phase 3: DB insert (batched)
        t3 = time.time()
        inserted = 0
        if records:
            await db.connect()
            inserted = await db.insert_ticks(records, batch_size=self.config.db_batch_size)
            await db.close()
        insert_elapsed = time.time() - t3
        print(f"[summary] insert    | inserted={inserted:,} | {insert_elapsed:.2f}s")

        total_elapsed = time.time() - t0
        print(f"[done] timeframe {interval} | total={total_elapsed:.2f}s")
        return inserted

    async def run_all(self) -> None:
        overall_start = time.time()
        total = 0
        for interval, period in self.config.intervals:
            try:
                total += await self.run_timeframe(interval, period)
            except Exception as exc:
                print(f"[error] interval={interval} | {exc}")
        overall_elapsed = time.time() - overall_start
        rate = total / overall_elapsed if overall_elapsed > 0 else 0
        print("\n" + "=" * 72)
        print(f"[complete] ticks={total:,} | time={overall_elapsed:.2f}s | rate={rate:,.0f} rec/s")
        print("=" * 72)


async def main() -> None:
    orchestrator = BackfillOrchestrator()
    await orchestrator.run_all()


if __name__ == "__main__":
    asyncio.run(main())