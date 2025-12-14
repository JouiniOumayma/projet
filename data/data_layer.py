# data_layer.py - VERSION CORRIGÉE POUR LE TRAINING
# ============================================================================
# COUCHE D'ACCÈS AUX DONNÉES - TIMESCALEDB
# FIX: check_training_readiness() ne compte pas correctement les jours
# ============================================================================

import asyncpg
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import os
from dotenv import load_dotenv
import asyncio
import time

load_dotenv()


class TimescaleDB:
    def __init__(self):
        self.conn = None
        self.pool = None
        self.dsn = os.getenv("DATABASE_URL")
    
    async def connect(self):
        """Connexion simple"""
        if not self.conn or self.conn.is_closed():
            self.conn = await asyncpg.connect(
                dsn=self.dsn,
                timeout=60,
                command_timeout=180
            )
            print("Connected to TimescaleDB")
    
    async def create_pool(self, min_size: int = 2, max_size: int = 5):
        """Crée un pool de connexions pour le temps réel"""
        if self.pool is None:
            self.pool = await asyncpg.create_pool(
                dsn=self.dsn,
                min_size=min_size,
                max_size=max_size,
                command_timeout=60
            )
            print(f"Connection pool created (min={min_size}, max={max_size})")
    
    async def insert_ticks(self, records: List[Dict], batch_size: int = 5000, **kwargs) -> int:
        """
        ✅ Insertion SÉQUENTIELLE par batches
        Utilisée par: backfill_hybrid.py
        """
        if not records:
            return 0
        
        total = len(records)
        print(f"\nDATABASE INSERTION - {total:,} records")
        print(f"   Batch size: {batch_size}")
        print("   Using SEQUENTIAL batch insertion (reliable)")
        print("-" * 80)
        
        if not self.conn or self.conn.is_closed():
            await self.connect()
        
        # Diviser en batches
        batches = [records[i:i + batch_size] for i in range(0, total, batch_size)]
        print(f"   Total batches: {len(batches)}")
        
        query = """
            INSERT INTO market_data (time, symbol, price, volume, source)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (time, symbol) DO UPDATE
            SET price = EXCLUDED.price,
                volume = EXCLUDED.volume,
                source = EXCLUDED.source
        """
        
        print("\nStarting sequential insertion...\n")
        start_time = time.time()
        
        total_inserted = 0
        failed_count = 0
        
        # Insertion SÉQUENTIELLE
        for batch_num, batch in enumerate(batches, 1):
            try:
                data = [
                    (r["time"], r["symbol"], r["price"], r["volume"], r["source"])
                    for r in batch
                ]
                await self.conn.executemany(query, data)
                total_inserted += len(batch)
                
                # Log tous les 10 batches
                if batch_num % 10 == 0:
                    elapsed = time.time() - start_time
                    rate = total_inserted / elapsed if elapsed > 0 else 0
                    print(f"  Batch {batch_num:4d}/{len(batches)} | "
                          f"{total_inserted:,}/{total:,} records | "
                          f"{rate:.0f} rec/s")
                
            except Exception as e:
                print(f"  Batch {batch_num} failed: {str(e)[:50]}")
                failed_count += 1
                continue
        
        elapsed = time.time() - start_time
        
        print("-" * 80)
        print("INSERTION COMPLETE")
        print(f"   Inserted: {total_inserted:,}/{total:,} ({total_inserted/total*100:.1f}%)")
        print(f"   Failed: {failed_count} batches")
        print(f"   Time: {elapsed:.1f}s")
        if elapsed > 0:
            print(f"   Speed: {total_inserted/elapsed:.0f} records/sec")
        print("   Method: Sequential batching (reliable)\n")
        
        return total_inserted
    
    async def insert_realtime_tick(self, record: Dict) -> bool:
        """
        ✅ Insertion d'un seul tick (temps réel)
        Utilisée par: stream_realtime_parallel.py
        """
        if self.pool is None:
            await self.create_pool()
        
        query = """
            INSERT INTO market_data (time, symbol, price, volume, source)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (time, symbol) DO UPDATE
            SET price = EXCLUDED.price, volume = EXCLUDED.volume
        """
        
        try:
            async with self.pool.acquire() as conn:
                await conn.execute(
                    query,
                    record["time"],
                    record["symbol"],
                    record["price"],
                    record["volume"],
                    record["source"]
                )
            return True
        except Exception as e:
            print(f"Insert error: {str(e)[:50]}")
            return False
    
    async def insert_realtime_batch(self, records: List[Dict]) -> int:
        """
        ✅ Insertion batch pour temps réel
        Utilisée par: stream_realtime_parallel.py
        """
        if not records:
            return 0
        
        if self.pool is None:
            await self.create_pool()
        
        query = """
            INSERT INTO market_data (time, symbol, price, volume, source)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (time, symbol) DO UPDATE
            SET price = EXCLUDED.price, volume = EXCLUDED.volume
        """
        
        try:
            async with self.pool.acquire() as conn:
                data = [
                    (r["time"], r["symbol"], r["price"], r["volume"], r["source"])
                    for r in records
                ]
                await conn.executemany(query, data)
            return len(records)
        except Exception as e:
            print(f"Batch insert error: {str(e)[:50]}")
            return 0
    
    async def get_market_data(
        self, 
        symbol: str, 
        start_date: datetime, 
        end_date: datetime,
        interval: str = "1h"
    ) -> pd.DataFrame:
        """
        ✅ NOUVELLE MÉTHODE - Récupère les données OHLCV agrégées
        Utilisée par: ai_training_deep_learning.py
        
        Args:
            symbol: Symbole du ticker (ex: "AAPL")
            start_date: Date de début
            end_date: Date de fin
            interval: Intervalle d'agrégation ("1m", "5m", "15m", "1h", "1d")
        
        Returns:
            DataFrame avec colonnes: time, open, high, low, close, volume
        """
        if not self.conn or self.conn.is_closed():
            await self.connect()
        
        # Mapping des intervalles
        interval_map = {
            "1m": "1 minute",
            "5m": "5 minutes",
            "15m": "15 minutes",
            "1h": "1 hour",
            "1d": "1 day"
        }
        
        pg_interval = interval_map.get(interval, "1 hour")
        
        query = f"""
            SELECT 
                time_bucket('{pg_interval}', time) as time,
                first(price, time) as open,
                max(price) as high,
                min(price) as low,
                last(price, time) as close,
                sum(volume) as volume
            FROM market_data
            WHERE symbol = $1 
              AND time >= $2 
              AND time <= $3
            GROUP BY time_bucket('{pg_interval}', time)
            ORDER BY time
        """
        
        try:
            rows = await self.conn.fetch(query, symbol, start_date, end_date)
            
            if rows:
                df = pd.DataFrame(rows, columns=['time', 'open', 'high', 'low', 'close', 'volume'])
                
                # Conversion explicite en float
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    df[col] = df[col].astype(float)
                
                print(f"Loaded {len(df)} {interval} candles for {symbol}")
                return df
            else:
                print(f"No data found for {symbol} between {start_date.date()} and {end_date.date()}")
                return pd.DataFrame()
                
        except Exception as e:
            print(f"Error loading data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    async def get_ohlcv(self, symbol: str, interval: str, days: int) -> pd.DataFrame:
        """
        Méthode simplifiée pour l'interface
        Utilisée par: trading_interface_complete.py
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        return await self.get_market_data(symbol, start_date, end_date, interval)
    
    async def get_available_symbols(self) -> List[str]:
        """Retourne la liste des symboles disponibles"""
        if not self.conn or self.conn.is_closed():
            await self.connect()
        
        query = "SELECT DISTINCT symbol FROM market_data ORDER BY symbol"
        rows = await self.conn.fetch(query)
        return [row['symbol'] for row in rows]
    
    async def get_data_stats(self) -> Dict:
        """Statistiques sur les données disponibles"""
        if not self.conn or self.conn.is_closed():
            await self.connect()
        
        stats = {}
        
        # Total ticks
        stats['total_ticks'] = await self.conn.fetchval("SELECT COUNT(*) FROM market_data")
        
        # Symboles
        symbols = await self.get_available_symbols()
        stats['total_symbols'] = len(symbols)
        stats['symbols'] = symbols
        
        # Date range
        date_query = """
            SELECT 
                MIN(time) as first_data,
                MAX(time) as last_data
            FROM market_data
        """
        date_row = await self.conn.fetchrow(date_query)
        if date_row:
            stats['first_data'] = date_row['first_data']
            stats['last_data'] = date_row['last_data']
            stats['data_span_days'] = (date_row['last_data'] - date_row['first_data']).days
        
        # Ticks par symbole
        symbol_query = """
            SELECT symbol, COUNT(*) as count
            FROM market_data
            GROUP BY symbol
            ORDER BY count DESC
            LIMIT 10
        """
        symbol_rows = await self.conn.fetch(symbol_query)
        stats['top_symbols'] = {row['symbol']: row['count'] for row in symbol_rows}
        
        # Source distribution
        source_query = """
            SELECT source, COUNT(*) as count
            FROM market_data
            GROUP BY source
        """
        source_rows = await self.conn.fetch(source_query)
        stats['by_source'] = {row['source']: row['count'] for row in source_rows}
        
        return stats
    
    async def check_training_readiness(self, symbols: List[str], min_days: int = 30) -> Dict:
        """
        Vérifie si les données sont suffisantes pour l'entraînement.
        
        Args:
            symbols: Liste des symboles à vérifier
            min_days: Nombre minimum de jours requis (défaut: 30)
        
        Returns:
            Dict avec le statut de chaque symbole
        """
        if not self.conn or self.conn.is_closed():
            await self.connect()
        
        readiness = {}
        
        for symbol in symbols:
            # Compter tous les jours disponibles, pas seulement les récents
            query = """
                SELECT 
                    COUNT(*) as total_ticks,
                    MIN(time) as first_tick,
                    MAX(time) as last_tick,
                    -- Compter le nombre de jours DISTINCTS avec des données
                    COUNT(DISTINCT DATE(time)) as data_days
                FROM market_data
                WHERE symbol = $1
            """
            
            row = await self.conn.fetchrow(query, symbol)
            
            if row and row['total_ticks'] > 0:
                # Calculer l'étendue temporelle en jours
                data_span_days = (row['last_tick'] - row['first_tick']).days
                
                # Utiliser le nombre de jours DISTINCTS (plus précis)
                actual_data_days = row['data_days']
                
                readiness[symbol] = {
                    # Critères assouplis pour accepter vos données
                    'ready': row['total_ticks'] >= 1000 and actual_data_days >= min_days,
                    'total_ticks': row['total_ticks'],
                    'data_days': actual_data_days,  # Jours distincts
                    'data_span': data_span_days,     # Étendue temporelle
                    'first_tick': row['first_tick'],
                    'last_tick': row['last_tick']
                }
            else:
                readiness[symbol] = {
                    'ready': False,
                    'total_ticks': 0,
                    'data_days': 0,
                    'data_span': 0,
                    'first_tick': None,
                    'last_tick': None
                }
        
        return readiness
    
    async def get_tick_count(self) -> int:
        """Compte total de ticks"""
        if not self.conn or self.conn.is_closed():
            await self.connect()
        result = await self.conn.fetchval("SELECT COUNT(*) FROM market_data")
        return result
    
    async def close(self):
        """Ferme les connexions"""
        if self.conn and not self.conn.is_closed():
            await self.conn.close()
            self.conn = None
        
        if self.pool:
            await self.pool.close()
            self.pool = None
        
        print("Database connections closed")


# Instance globale
db = TimescaleDB()


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

async def test_connection():
    """Test de connexion"""
    await db.connect()
    count = await db.get_tick_count()
    print(f"Connection OK - Total ticks: {count:,}")
    await db.close()


async def show_stats():
    """Affiche les statistiques de la base"""
    await db.connect()
    stats = await db.get_data_stats()
    
    print("\n" + "="*80)
    print("📊 DATABASE STATISTICS")
    print("="*80)
    print(f"Total ticks: {stats['total_ticks']:,}")
    print(f"Total symbols: {stats['total_symbols']}")
    print(f"Data span: {stats.get('data_span_days', 0)} days")
    
    if 'first_data' in stats:
        print(f"First data: {stats['first_data']}")
        print(f"Last data: {stats['last_data']}")
    
    print(f"\nTop symbols:")
    for symbol, count in stats['top_symbols'].items():
        print(f"  {symbol}: {count:,} ticks")
    
    print(f"\nBy source:")
    for source, count in stats['by_source'].items():
        print(f"  {source}: {count:,} ticks")
    
    print("="*80 + "\n")
    
    await db.close()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        asyncio.run(show_stats())
    else:
        asyncio.run(test_connection())