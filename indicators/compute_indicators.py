"""
compute_indicators.py
Parallel computation of technical indicators (class-based, no icons).
"""

import asyncio
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data.data_layer import db
from data.data_config import get_symbols


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class IndicatorConfig:
    symbols: Tuple[str, ...]
    days: int = 30
    workers: int | None = None  # None -> use all cores


def _normalize_symbols(symbols: Tuple[str, ...]) -> Tuple[str, ...]:
    # For DB we store BTC-USD as BTC; strip suffix when needed
    cleaned = []
    for sym in symbols:
        cleaned.append(sym.replace("-USD", ""))
    return tuple(cleaned)


DEFAULT_CONFIG = IndicatorConfig(symbols=_normalize_symbols(get_symbols()))


# -----------------------------------------------------------------------------
# Indicator computation (CPU-bound)
# -----------------------------------------------------------------------------

def _compute_indicators(args: Tuple[str, pd.DataFrame]) -> Dict:
    symbol, df = args
    if df.empty:
        return {"symbol": symbol, "dataframe": pd.DataFrame(), "stats": {}}

    import os

    pid = os.getpid()
    start_time = time.time()

    # Float conversions
    df = df.copy()
    df["close"] = df["close"].astype(float)
    df["open"] = df["open"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["volume"] = df["volume"].astype(float)

    df["returns"] = df["close"].pct_change()

    window = min(20, len(df))
    df["volatility"] = df["returns"].rolling(window=window).std()

    if len(df) >= 14:
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, 1e-10)
        df["rsi"] = 100 - (100 / (1 + rs))
    else:
        df["rsi"] = 50

    if len(df) >= 26:
        exp1 = df["close"].ewm(span=12, adjust=False).mean()
        exp2 = df["close"].ewm(span=26, adjust=False).mean()
        df["macd"] = exp1 - exp2
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]
    else:
        df["macd"] = 0
        df["macd_signal"] = 0
        df["macd_hist"] = 0

    if len(df) >= 20:
        df["bb_middle"] = df["close"].rolling(window=20).mean()
        df["bb_std"] = df["close"].rolling(window=20).std()
        df["bb_upper"] = df["bb_middle"] + (df["bb_std"] * 2)
        df["bb_lower"] = df["bb_middle"] - (df["bb_std"] * 2)
    else:
        df["bb_middle"] = df["close"]
        df["bb_upper"] = df["close"]
        df["bb_lower"] = df["close"]

    if len(df) >= 50:
        df["sma_20"] = df["close"].rolling(window=20).mean()
        df["sma_50"] = df["close"].rolling(window=50).mean()
    else:
        df["sma_20"] = df["close"]
        df["sma_50"] = df["close"]

    if len(df) >= 60:
        rolling_returns = df["returns"].rolling(window=60)
        mean_ret = rolling_returns.mean()
        std_ret = rolling_returns.std().replace(0, 1e-10)
        df["sharpe_ratio"] = (mean_ret / std_ret) * np.sqrt(252)
    else:
        df["sharpe_ratio"] = 0

    cumulative = (1 + df["returns"].fillna(0)).cumprod()
    running_max = cumulative.cummax()
    df["drawdown"] = (cumulative - running_max) / running_max.replace(0, 1e-10)

    stats = {
        "symbol": symbol,
        "total_return": float(df["returns"].sum()),
        "annualized_return": float(df["returns"].mean() * 252),
        "volatility": float(df["volatility"].mean()),
        "sharpe_ratio": float(df["sharpe_ratio"].iloc[-1]) if len(df) >= 60 else 0.0,
        "max_drawdown": float(df["drawdown"].min()),
        "current_rsi": float(df["rsi"].iloc[-1]) if len(df) >= 14 else 50.0,
        "data_points": len(df),
    }

    elapsed = time.time() - start_time
    print(
        f"[PID {pid}] {symbol:10} | Return {stats['total_return']:+.2%} | "
        f"Vol {stats['volatility']:.4f} | {elapsed:.2f}s"
    )

    return {"symbol": symbol, "dataframe": df, "stats": stats}


def _compute_correlation_matrix(all_dataframes: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    print(f"\nComputing correlation matrix for {len(all_dataframes)} assets...")

    if len(all_dataframes) < 2:
        print("Need at least 2 assets for correlation matrix")
        return pd.DataFrame()

    returns_df = pd.DataFrame()
    for symbol, df in all_dataframes.items():
        if "returns" in df.columns and not df["returns"].empty:
            returns_df[symbol] = df["returns"]

    if not returns_df.empty and len(returns_df.columns) >= 2:
        corr_matrix = returns_df.corr()
        print(f"Correlation matrix computed: {corr_matrix.shape}")
        return corr_matrix

    print("No data for correlation matrix")
    return pd.DataFrame()


# -----------------------------------------------------------------------------
# Pipeline class
# -----------------------------------------------------------------------------

class IndicatorPipeline:
    def __init__(self, config: IndicatorConfig = DEFAULT_CONFIG):
        self.config = config

    async def load_market_data(self) -> Dict[str, pd.DataFrame]:
        print(f"\nLoading data from TimescaleDB for {len(self.config.symbols)} symbols...")
        await db.connect()

        data_dict: Dict[str, pd.DataFrame] = {}
        for symbol in self.config.symbols:
            df = await db.get_ohlcv(symbol, "1h", self.config.days)
            if not df.empty:
                data_dict[symbol] = df
                print(f"Loaded {symbol:10} | {len(df)} rows")
            else:
                print(f"No data for {symbol}")

        await db.close()
        return data_dict

    def compute_indicators_parallel(self, data_dict: Dict[str, pd.DataFrame]) -> Tuple[Dict, pd.DataFrame]:
        if not data_dict:
            print("No data to process")
            return {}, pd.DataFrame()

        workers = self.config.workers
        start_time = time.time()

        tasks_args = list(data_dict.items())
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_compute_indicators, tasks_args))

        computed_data: Dict[str, pd.DataFrame] = {}
        all_stats: Dict[str, Dict] = {}

        for result in results:
            symbol = result["symbol"]
            if not result["dataframe"].empty:
                computed_data[symbol] = result["dataframe"]
                all_stats[symbol] = result["stats"]

        corr_matrix = _compute_correlation_matrix(computed_data)

        elapsed = time.time() - start_time
        print(
            f"\nCompleted indicator computation | symbols={len(computed_data)}/{len(data_dict)} "
            f"| time={elapsed:.2f}s | workers={workers or 'auto'}"
        )
        return all_stats, corr_matrix

    @staticmethod
    def display_results(stats: Dict, corr_matrix: pd.DataFrame) -> None:
        if not stats:
            print("No results to display")
            return

        stats_df = pd.DataFrame(stats).T
        numeric_cols = [
            "total_return",
            "annualized_return",
            "volatility",
            "sharpe_ratio",
            "max_drawdown",
            "current_rsi",
            "data_points",
        ]
        for col in numeric_cols:
            if col in stats_df.columns:
                stats_df[col] = pd.to_numeric(stats_df[col], errors="coerce")

        stats_df = stats_df.sort_values("annualized_return", ascending=False)

        print("\nTop performers (annualized return):")
        print(stats_df[["annualized_return", "volatility", "sharpe_ratio", "max_drawdown"]].head(5))

        print("\nHighest risk (volatility):")
        print(stats_df[["volatility", "annualized_return"]].nlargest(5, "volatility"))

        print("\nBest Sharpe ratio:")
        valid_sharpe = stats_df[stats_df["sharpe_ratio"] != 0]
        if not valid_sharpe.empty:
            print(valid_sharpe[["sharpe_ratio", "annualized_return", "volatility"]].nlargest(5, "sharpe_ratio"))

        if not corr_matrix.empty and len(corr_matrix) >= 2:
            sample_size = min(5, len(corr_matrix))
            print("\nCorrelation matrix (sample):")
            print(corr_matrix.iloc[:sample_size, :sample_size].round(3))

            corr_unstack = corr_matrix.unstack()
            corr_unstack = corr_unstack[corr_unstack < 1.0]
            if len(corr_unstack) > 0:
                top_corr = corr_unstack.nlargest(5)
                print("\nHighest correlations:")
                for (sym1, sym2), corr in top_corr.items():
                    print(f"   {sym1:10} <-> {sym2:10} : {corr:+.3f}")


async def main() -> None:
    pipeline = IndicatorPipeline()
    data_dict = await pipeline.load_market_data()
    if not data_dict:
        print("No data loaded. Run backfill first.")
        return
    stats, corr_matrix = pipeline.compute_indicators_parallel(data_dict)
    pipeline.display_results(stats, corr_matrix)


if __name__ == "__main__":
    asyncio.run(main())