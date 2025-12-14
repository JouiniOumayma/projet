"""
portfolio_optimizer.py
Portfolio optimization using PSO (class-based, no icons).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data.data_layer import db

try:
    import pyswarms as ps
except ImportError:
    raise SystemExit("Install PySwarms: pip install pyswarms")


@dataclass(frozen=True)
class PSOConfig:
    days: int = 90
    n_particles: int = 500
    iterations: int = 300


class PortfolioOptimizer:
    """Particle Swarm Optimization for portfolio weights."""

    def __init__(self, symbols: List[str], portfolio_name: str = "Portfolio", config: PSOConfig = PSOConfig()):
        self.symbols = symbols
        self.portfolio_name = portfolio_name
        self.config = config
        self.returns_df: pd.DataFrame | None = None
        self.expected_returns = None
        self.cov_matrix = None
        self.optimal_weights = None
        self.optimal_sharpe = None
        self.optimization_time = None
        self.cost_history = None

    async def load_market_data(self) -> pd.DataFrame:
        print(f"[{self.portfolio_name}] loading data for {len(self.symbols)} symbols")

        await db.connect()
        all_returns: Dict[str, pd.Series] = {}

        for symbol in self.symbols:
            db_symbol = symbol.replace("-USD", "")
            df = await db.get_ohlcv(db_symbol, "1h", self.config.days)
            if not df.empty and len(df) > 10:
                df["returns"] = df["close"].pct_change()
                all_returns[symbol] = df["returns"].dropna()
                print(f"  loaded {symbol:10} | {len(df)} rows")
            else:
                print(f"  insufficient data for {symbol}")

        await db.close()

        if len(all_returns) < 2:
            raise ValueError(f"[{self.portfolio_name}] need at least 2 assets with data")

        self.returns_df = pd.DataFrame(all_returns).dropna()
        self.symbols = list(self.returns_df.columns)
        print(f"  usable assets: {len(self.symbols)}, returns rows: {len(self.returns_df)}")
        return self.returns_df

    def compute_portfolio_metrics(self) -> None:
        if self.returns_df is None or self.returns_df.empty:
            raise ValueError("No returns data; load data first.")
        # Annualize using hourly data → 252 trading days * 24 hours
        self.expected_returns = self.returns_df.mean() * (252 * 24)
        self.cov_matrix = self.returns_df.cov() * (252 * 24)

    def objective_function(self, weights: np.ndarray) -> np.ndarray:
        n_particles = weights.shape[0]
        sharpe_ratios = np.zeros(n_particles)

        for i in range(n_particles):
            w = weights[i]
            portfolio_return = np.dot(w, self.expected_returns)
            portfolio_variance = np.dot(w.T, np.dot(self.cov_matrix, w))
            portfolio_std = np.sqrt(portfolio_variance)
            sharpe = portfolio_return / portfolio_std if portfolio_std > 0 else 0
            sharpe_ratios[i] = -sharpe  # minimize negative Sharpe
        return sharpe_ratios

    def optimize(self, verbose: bool = True) -> None:
        if self.expected_returns is None or self.cov_matrix is None:
            raise ValueError("Call compute_portfolio_metrics() before optimize().")

        cfg = self.config
        if verbose:
            print(f"\n[{self.portfolio_name}] PSO optimization")
            print(f"  particles={cfg.n_particles} iterations={cfg.iterations} assets={len(self.symbols)}")

        start_time = time.time()
        n_assets = len(self.symbols)
        bounds = (np.zeros(n_assets), np.ones(n_assets))
        options = {"c1": 0.5, "c2": 0.3, "w": 0.9}

        optimizer = ps.single.GlobalBestPSO(
            n_particles=cfg.n_particles,
            dimensions=n_assets,
            options=options,
            bounds=bounds,
        )

        def normalize(weights: np.ndarray) -> np.ndarray:
            return weights / weights.sum()

        cost, pos = optimizer.optimize(self.objective_function, iters=cfg.iterations, verbose=verbose)

        self.optimal_weights = normalize(pos)
        self.optimal_sharpe = -cost
        self.optimization_time = time.time() - start_time
        self.cost_history = optimizer.cost_history

        if verbose:
            print(f"  done in {self.optimization_time:.2f}s | sharpe={self.optimal_sharpe:.4f}")

    def get_portfolio_stats(self) -> Dict:
        if self.optimal_weights is None or self.expected_returns is None or self.cov_matrix is None:
            raise ValueError("Run optimize() first.")

        portfolio_return = np.dot(self.optimal_weights, self.expected_returns)
        portfolio_variance = np.dot(self.optimal_weights.T, np.dot(self.cov_matrix, self.optimal_weights))
        portfolio_std = np.sqrt(portfolio_variance)

        weights_dict = {symbol: float(weight) for symbol, weight in zip(self.symbols, self.optimal_weights)}

        return {
            "portfolio_name": self.portfolio_name,
            "symbols": self.symbols,
            "weights": weights_dict,
            "expected_return": float(portfolio_return),
            "volatility": float(portfolio_std),
            "sharpe_ratio": float(self.optimal_sharpe),
            "optimization_time": self.optimization_time,
            "n_assets": len(self.symbols),
        }

    def display_results(self) -> None:
        if self.optimal_weights is None:
            print("No optimization results. Run optimize() first.")
            return

        stats = self.get_portfolio_stats()
        print("\n" + "=" * 72)
        print(f"{stats['portfolio_name'].upper()} - ALLOCATION")
        print("=" * 72)

        sorted_weights = sorted(stats["weights"].items(), key=lambda x: x[1], reverse=True)
        for symbol, weight in sorted_weights:
            bar_length = int(weight * 50)
            bar = "#" * bar_length + "." * (50 - bar_length)
            print(f"  {symbol:10} : {weight*100:5.1f}%  {bar}")

        print("\nMetrics:")
        print(f"  Expected return : {stats['expected_return']*100:+6.2f}%/year")
        print(f"  Volatility      : {stats['volatility']*100:6.2f}%/year")
        print(f"  Sharpe ratio    : {stats['sharpe_ratio']:6.4f}")
        print(f"  Optimization    : {stats['optimization_time']:.2f}s")
        print("=" * 72 + "\n")


async def optimize_single_portfolio(
    symbols: List[str],
    portfolio_name: str,
    days: int = 90,
    n_particles: int = 500,
    iterations: int = 300,
) -> Dict:
    optimizer = PortfolioOptimizer(symbols, portfolio_name, PSOConfig(days=days, n_particles=n_particles, iterations=iterations))
    await optimizer.load_market_data()
    optimizer.compute_portfolio_metrics()
    optimizer.optimize(verbose=True)
    return optimizer.get_portfolio_stats()


async def main() -> None:
    symbols = ["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN"]
    start_time = time.time()

    stats = await optimize_single_portfolio(
        symbols=symbols,
        portfolio_name="Tech Portfolio",
        days=90,
        n_particles=500,
        iterations=300,
    )

    total_time = time.time() - start_time
    print(f"Completed in {total_time:.2f}s including data load")

    optimizer = PortfolioOptimizer(symbols, portfolio_name="Tech Portfolio")
    optimizer.optimal_weights = np.array([stats["weights"][s] for s in symbols])
    optimizer.optimal_sharpe = stats["sharpe_ratio"]
    optimizer.optimization_time = stats["optimization_time"]
    optimizer.symbols = symbols
    optimizer.expected_returns = None
    optimizer.cov_matrix = None
    optimizer.display_results()


if __name__ == "__main__":
    asyncio.run(main())