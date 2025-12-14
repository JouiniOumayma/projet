"""
portfolio_distributed_ray.py
Distributed portfolio optimization with Ray (class-based, no icons).
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

from portfolio.portfolio_optimizer import optimize_single_portfolio

try:
    import ray
except ImportError:
    raise SystemExit("Install Ray: pip install ray")


@dataclass(frozen=True)
class PortfolioSpec:
    symbols: Tuple[str, ...]
    days: int = 90
    n_particles: int = 500
    iterations: int = 300


DEFAULT_PORTFOLIOS: Dict[str, PortfolioSpec] = {
    "Tech Giants": PortfolioSpec(symbols=("AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "META", "TSLA", "AMD")),
    "Finance": PortfolioSpec(symbols=("JPM", "BAC", "GS", "MS", "C", "WFC", "BLK", "V", "MA")),
    "Crypto": PortfolioSpec(symbols=("BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD")),
}


@ray.remote
def optimize_portfolio_ray(name: str, spec: PortfolioSpec) -> Dict:
    worker_id = os.getpid()
    print(f"[ray worker {worker_id}] optimizing {name} ({len(spec.symbols)} assets)")
    start_time = time.time()

    result = asyncio.run(
        optimize_single_portfolio(
            symbols=list(spec.symbols),
            portfolio_name=name,
            days=spec.days,
            n_particles=spec.n_particles,
            iterations=spec.iterations,
        )
    )

    elapsed = time.time() - start_time
    print(f"[ray worker {worker_id}] done {name} in {elapsed:.2f}s | sharpe={result['sharpe_ratio']:.4f}")
    return result


async def optimize_sequential(portfolios: Dict[str, PortfolioSpec]) -> tuple[List[Dict], float]:
    print("\n=== Sequential optimization ===")
    start_time = time.time()
    results = []
    for name, spec in portfolios.items():
        print(f"processing {name} ...")
        result = await optimize_single_portfolio(
            symbols=list(spec.symbols),
            portfolio_name=name,
            days=spec.days,
            n_particles=spec.n_particles,
            iterations=spec.iterations,
        )
        results.append(result)
    total_time = time.time() - start_time
    return results, total_time


def optimize_distributed(portfolios: Dict[str, PortfolioSpec]) -> tuple[List[Dict], float]:
    print("\n=== Ray distributed optimization ===")
    start_time = time.time()
    futures = []
    for name, spec in portfolios.items():
        futures.append(optimize_portfolio_ray.remote(name=name, spec=spec))
        print(f"submitted task for {name}")
    results = ray.get(futures)
    total_time = time.time() - start_time
    return results, total_time


def display_comparison(
    sequential_results: List[Dict],
    sequential_time: float,
    distributed_results: List[Dict],
    distributed_time: float,
    total_portfolios: int,
) -> None:
    if not distributed_results:
        print("\n=== Performance comparison ===")
        print("Aucun résultat valide à afficher (tous les Sharpe ratios sont nuls)")
        return
    
    print("\n=== Performance comparison ===")
    print(f"{'Portfolio':<20} {'Sharpe':<10} {'Return/yr':<12} {'Vol/yr':<12}")
    for result in distributed_results:
        print(
            f"{result['portfolio_name']:<20} "
            f"{result['sharpe_ratio']:<10.4f} "
            f"{result['expected_return']*100:<11.2f}% "
            f"{result['volatility']*100:<11.2f}%"
        )

    print("\nExecution time:")
    print(f"  Sequential : {sequential_time:8.2f}s")
    print(f"  Distributed: {distributed_time:8.2f}s")

    speedup = sequential_time / distributed_time if distributed_time > 0 else 0
    efficiency = (speedup / max(1, total_portfolios)) * 100
    print(f"Speedup: {speedup:.2f}x | Efficiency: {efficiency:.1f}%")


def display_allocations(results: List[Dict]) -> None:
    if not results:
        print("\n=== Detailed allocations ===")
        print("Aucune allocation valide à afficher")
        return
    
    print("\n=== Detailed allocations ===")
    for result in results:
        print(f"{result['portfolio_name'].upper()}")
        sorted_weights = sorted(result["weights"].items(), key=lambda x: x[1], reverse=True)
        for symbol, weight in sorted_weights:
            bar = "#" * int(weight * 40)
            print(f"  {symbol:10} : {weight*100:5.1f}% {bar}")
        print(
            f"  Return {result['expected_return']*100:+6.2f}%/yr | "
            f"Vol {result['volatility']*100:6.2f}%/yr | "
            f"Sharpe {result['sharpe_ratio']:6.4f} | "
            f"Time {result['optimization_time']:.2f}s"
        )
        print("-" * 60)


async def main() -> None:
    portfolios = DEFAULT_PORTFOLIOS
    total_portfolios = len(portfolios)
    
    print("Portfolios:")
    for name, spec in portfolios.items():
        print(f"  {name:15} {len(spec.symbols)} assets")

    seq_results, seq_time = await optimize_sequential(portfolios)

    if ray.is_initialized():
        ray.shutdown()
    ray.init(ignore_reinit_error=True, logging_level="ERROR", num_cpus=len(portfolios))

    dist_results, dist_time = optimize_distributed(portfolios)

    ray.shutdown()

    # Filtrer les résultats invalides (Sharpe ratio nul ou quasi-nul)
    valid_seq_results = [r for r in seq_results if r['sharpe_ratio'] > 0.0001]
    valid_dist_results = [r for r in dist_results if r['sharpe_ratio'] > 0.0001]
    
    print(f"\n{len(valid_dist_results)}/{total_portfolios} portfolios avec résultats valides")
    
    if len(valid_dist_results) < total_portfolios:
        invalid_portfolios = [r['portfolio_name'] for r in dist_results if r['sharpe_ratio'] <= 0.0001]
        print(f"Portfolios exclus (Sharpe ratio nul): {', '.join(invalid_portfolios)}")

    display_comparison(valid_seq_results, seq_time, valid_dist_results, dist_time, total_portfolios)
    display_allocations(valid_dist_results)


if __name__ == "__main__":
    asyncio.run(main())