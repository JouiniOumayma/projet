"""
data_config.py
Centralized configuration with sane defaults + .env overrides.

Env vars (optional):
- DATA_SYMBOLS: comma-separated symbols (e.g., "AAPL,MSFT,BTC-USD")
- BACKFILL_INTERVALS: semicolon-separated interval:period pairs (e.g., "1m:7d;5m:60d")
- BACKFILL_DB_BATCH: int, batch size for inserts
- BACKFILL_CPU_WORKERS: int, process pool size (default: all cores)
- REALTIME_THREADS: int, number of threads for realtime collector
- REALTIME_UPDATE_SEC: int, seconds between polls
- REALTIME_MIN_BATCH: int, min batch size before insert
"""

from __future__ import annotations

import os
from typing import List, Tuple

from dotenv import load_dotenv

load_dotenv()


# Defaults
DEFAULT_SYMBOLS: Tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "TSLA",
    "AMD",
    "INTC",
    "NFLX",
    "JPM",
    "BAC",
    "GS",
    "MS",
    "C",
    "WFC",
    "BLK",
    "V",
    "MA",
    "AXP",
    "BTC-USD",
    "ETH-USD",
    "BNB-USD",
    "SOL-USD",
    "XRP-USD",
    "ADA-USD",
    "DOGE-USD",
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "VTI",
    "GLD",
    "SLV",
    "TLT",
    "USO",
    "KO",
    "PEP",
    "WMT",
    "TGT",
    "NKE",
    "MCD",
    "SBUX",
    "DIS",
    "COST",
)

DEFAULT_INTERVALS: Tuple[Tuple[str, str], ...] = (
    ("1m", "7d"),
    ("5m", "60d"),
    ("15m", "60d"),
    ("1h", "730d"),
)

DEFAULT_DB_BATCH = 5_000
DEFAULT_CPU_WORKERS = None  # None => use all cores
DEFAULT_REALTIME_THREADS = 3
DEFAULT_REALTIME_UPDATE = 30
DEFAULT_REALTIME_MIN_BATCH = 15


def _parse_symbols(raw: str | None) -> Tuple[str, ...]:
    if not raw:
        return DEFAULT_SYMBOLS
    parts = [s.strip() for s in raw.split(",") if s.strip()]
    return tuple(parts) if parts else DEFAULT_SYMBOLS


def _parse_intervals(raw: str | None) -> Tuple[Tuple[str, str], ...]:
    if not raw:
        return DEFAULT_INTERVALS
    pairs: List[Tuple[str, str]] = []
    for item in raw.split(";"):
        if ":" in item:
            interval, period = item.split(":", 1)
            interval = interval.strip()
            period = period.strip()
            if interval and period:
                pairs.append((interval, period))
    return tuple(pairs) if pairs else DEFAULT_INTERVALS


def get_symbols() -> Tuple[str, ...]:
    return _parse_symbols(os.getenv("DATA_SYMBOLS"))


def get_backfill_intervals() -> Tuple[Tuple[str, str], ...]:
    return _parse_intervals(os.getenv("BACKFILL_INTERVALS"))


def get_backfill_db_batch() -> int:
    try:
        return int(os.getenv("BACKFILL_DB_BATCH", DEFAULT_DB_BATCH))
    except ValueError:
        return DEFAULT_DB_BATCH


def get_backfill_cpu_workers() -> int | None:
    raw = os.getenv("BACKFILL_CPU_WORKERS")
    if raw is None or raw.strip() == "":
        return DEFAULT_CPU_WORKERS
    try:
        val = int(raw)
        return val if val > 0 else DEFAULT_CPU_WORKERS
    except ValueError:
        return DEFAULT_CPU_WORKERS


def get_realtime_threads() -> int:
    try:
        val = int(os.getenv("REALTIME_THREADS", DEFAULT_REALTIME_THREADS))
        return val if val > 0 else DEFAULT_REALTIME_THREADS
    except ValueError:
        return DEFAULT_REALTIME_THREADS


def get_realtime_update_sec() -> int:
    try:
        val = int(os.getenv("REALTIME_UPDATE_SEC", DEFAULT_REALTIME_UPDATE))
        return val if val > 1 else DEFAULT_REALTIME_UPDATE
    except ValueError:
        return DEFAULT_REALTIME_UPDATE


def get_realtime_min_batch() -> int:
    try:
        val = int(os.getenv("REALTIME_MIN_BATCH", DEFAULT_REALTIME_MIN_BATCH))
        return val if val > 0 else DEFAULT_REALTIME_MIN_BATCH
    except ValueError:
        return DEFAULT_REALTIME_MIN_BATCH