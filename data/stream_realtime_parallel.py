# stream_realtime_sqlite.py
"""
Collecteur SQLite amélioré pour collecter BEAUCOUP de données
"""

import asyncio
import sqlite3
from datetime import datetime, timedelta
from queue import Queue
from threading import Lock, Thread
from typing import Dict, List
import time
import json
import pandas as pd

import yfinance as yf
from dotenv import load_dotenv

load_dotenv()


class HighVolumeDataCollector:
    """Collecteur haute fréquence pour plus de données"""
    
    def __init__(self):
        # Symboles populaires avec haute liquidité
        self.symbols = [
            "AAPL", "MSFT", "GOOGL", "AMZN", "META",
            "NVDA", "TSLA", "JPM", "V", "MA",
            "SPY", "QQQ", "BTC-USD", "ETH-USD"
        ]
        
        self.num_threads = 4  # Plus de threads
        self.update_interval_s = 5  # Plus fréquent (5s au lieu de 30s)
        self.data_queue = Queue()
        self.running = False
        self.lock = Lock()
        self.total_ticks = 0
        self.db_file = "trading_data_large.db"
        
        # Initialiser la base
        self._init_database()
        
        # Statistiques
        self.start_time = None
        self.symbol_stats = {symbol: {'ticks': 0, 'last_price': 0} for symbol in self.symbols}
    
    def _init_database(self):
        """Initialise SQLite avec table optimisée"""
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        
        # Table principale
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS market_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                symbol TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                interval TEXT DEFAULT '1m',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Index pour performances
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_symbol_timestamp ON market_data (symbol, timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON market_data (timestamp)")
        
        # Table pour OHLCV horaire (agrégé)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS hourly_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                date_hour DATETIME NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                UNIQUE(symbol, date_hour)
            )
        """)
        
        conn.commit()
        conn.close()
        print(f"✅ Base SQLite optimisée: {self.db_file}")
        print(f"📊 {len(self.symbols)} symboles surveillés")
    
    async def fetch_market_data(self, symbols: List[str]) -> List[Dict]:
        """Récupère les données marché avec plus d'infos"""
        async def fetch_single(symbol: str):
            try:
                # Récupérer les 5 dernières minutes (pour avoir OHLCV)
                df = yf.Ticker(symbol).history(period="1d", interval="1m")
                
                if df.empty or len(df) < 2:
                    return None
                
                # Dernière bougie
                latest = df.iloc[-1]
                previous = df.iloc[-2] if len(df) > 1 else latest
                
                tick_data = {
                    "timestamp": datetime.now(),
                    "symbol": symbol.replace("-USD", "").upper(),
                    "open": float(latest["Open"]),
                    "high": float(latest["High"]),
                    "low": float(latest["Low"]),
                    "close": float(latest["Close"]),
                    "volume": int(latest["Volume"]),
                    "interval": "1m",
                    "change": float(latest["Close"] - previous["Close"]),
                    "change_pct": float((latest["Close"] - previous["Close"]) / previous["Close"] * 100)
                }
                
                return tick_data
                
            except Exception as e:
                print(f"Erreur {symbol}: {str(e)[:50]}")
                return None
        
        # Récupérer en parallèle
        tasks = [fetch_single(sym) for sym in symbols]
        results = await asyncio.gather(*tasks)
        
        return [r for r in results if r is not None]
    
    def _thread_worker(self, thread_id: int, symbols_batch: List[str]):
        """Worker thread amélioré"""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        cycle = 0
        
        print(f"[Thread {thread_id}] Démarrage surveillance: {symbols_batch}")
        
        while self.running:
            cycle_start = time.time()
            
            try:
                # Récupérer les données
                records = loop.run_until_complete(self.fetch_market_data(symbols_batch))
                
                if records:
                    # Mettre dans la queue
                    self.data_queue.put(records)
                    
                    # Mettre à jour les stats
                    with self.lock:
                        self.total_ticks += len(records)
                        for record in records:
                            symbol = record['symbol']
                            if symbol in self.symbol_stats:
                                self.symbol_stats[symbol]['ticks'] += 1
                                self.symbol_stats[symbol]['last_price'] = record['close']
                    
                    cycle += 1
                    
                    # Afficher progress
                    if cycle % 20 == 0:  # Tous les 20 cycles
                        elapsed = time.time() - self.start_time
                        rate = self.total_ticks / elapsed if elapsed > 0 else 0
                        print(f"[Thread {thread_id}] Cycle {cycle:04d} | "
                              f"Ticks: {self.total_ticks:,} | "
                              f"Rate: {rate:.1f}/s")
                
            except Exception as exc:
                print(f"[Thread {thread_id}] Erreur cycle {cycle}: {exc}")
            
            # Timing précis
            elapsed = time.time() - cycle_start
            sleep_time = max(0, self.update_interval_s - elapsed)
            
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        loop.close()
        print(f"[Thread {thread_id}] Arrêté")
    
    def _db_writer(self):
        """Thread d'écriture base de données"""
        print("[DB Writer] Démarrage...")
        
        batch = []
        last_aggregation = time.time()
        
        while self.running:
            # Récupérer les données
            while not self.data_queue.empty():
                batch.extend(self.data_queue.get())
            
            # Insérer par lots
            if batch:
                try:
                    conn = sqlite3.connect(self.db_file)
                    cursor = conn.cursor()
                    
                    inserted = 0
                    for record in batch:
                        try:
                            cursor.execute("""
                                INSERT INTO market_data 
                                (timestamp, symbol, open, high, low, close, volume, interval)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """, (
                                record["timestamp"],
                                record["symbol"],
                                record["open"],
                                record["high"],
                                record["low"],
                                record["close"],
                                record["volume"],
                                record["interval"]
                            ))
                            inserted += 1
                        except Exception as e:
                            continue  # Ignorer les erreurs d'insertion
                    
                    conn.commit()
                    conn.close()
                    
                    if inserted > 0:
                        print(f"[DB Writer] Inséré {inserted} ticks")
                    
                    # Vider le batch
                    batch = []
                    
                except Exception as e:
                    print(f"[DB Writer] Erreur: {e}")
                    time.sleep(1)
            
            # Agrégation horaire (toutes les heures)
            current_time = time.time()
            if current_time - last_aggregation > 3600:  # 1 heure
                self._aggregate_hourly_data()
                last_aggregation = current_time
            
            time.sleep(0.1)  # Petit sleep pour CPU
        
        # Dernier batch
        if batch:
            try:
                conn = sqlite3.connect(self.db_file)
                cursor = conn.cursor()
                for record in batch:
                    cursor.execute("""
                        INSERT INTO market_data 
                        (timestamp, symbol, open, high, low, close, volume, interval)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        record["timestamp"],
                        record["symbol"],
                        record["open"],
                        record["high"],
                        record["low"],
                        record["close"],
                        record["volume"],
                        record["interval"]
                    ))
                conn.commit()
                conn.close()
            except:
                pass
    
    def _aggregate_hourly_data(self):
        """Agrège les données en OHLCV horaire"""
        try:
            conn = sqlite3.connect(self.db_file)
            
            # Pour chaque symbole
            for symbol in self.symbols:
                # Récupérer les dernières données
                df = pd.read_sql_query(f"""
                    SELECT timestamp, open, high, low, close, volume
                    FROM market_data 
                    WHERE symbol = '{symbol}' 
                    AND timestamp >= datetime('now', '-2 hours')
                    ORDER BY timestamp
                """, conn)
                
                if not df.empty:
                    # Convertir en horaire
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    df.set_index('timestamp', inplace=True)
                    
                    # Resample horaire
                    hourly = df.resample('1H').agg({
                        'open': 'first',
                        'high': 'max',
                        'low': 'min',
                        'close': 'last',
                        'volume': 'sum'
                    }).dropna()
                    
                    # Insérer
                    for idx, row in hourly.iterrows():
                        cursor = conn.cursor()
                        cursor.execute("""
                            INSERT OR REPLACE INTO hourly_data 
                            (symbol, date_hour, open, high, low, close, volume)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, (
                            symbol,
                            idx.strftime('%Y-%m-%d %H:00:00'),
                            float(row['open']),
                            float(row['high']),
                            float(row['low']),
                            float(row['close']),
                            int(row['volume'])
                        ))
                        conn.commit()
            
            conn.close()
            print("[Aggregation] Données horaires agrégées")
            
        except Exception as e:
            print(f"[Aggregation] Erreur: {e}")
    
    def _stats_monitor(self):
        """Thread de monitoring des statistiques"""
        while self.running:
            time.sleep(30)  # Toutes les 30 secondes
            
            with self.lock:
                elapsed = time.time() - self.start_time
                rate = self.total_ticks / elapsed if elapsed > 0 else 0
                
                print(f"\n📊 STATISTIQUES LIVE:")
                print(f"   Durée: {int(elapsed)}s")
                print(f"   Ticks totaux: {self.total_ticks:,}")
                print(f"   Taux: {rate:.1f} ticks/s")
                print(f"   Symboles actifs: {len([s for s in self.symbol_stats.values() if s['ticks'] > 0])}")
                
                # Top 5 symboles
                top_symbols = sorted(
                    [(s, stats['ticks']) for s, stats in self.symbol_stats.items()],
                    key=lambda x: x[1],
                    reverse=True
                )[:5]
                
                if top_symbols:
                    print("   Top 5 symboles:")
                    for symbol, count in top_symbols:
                        price = self.symbol_stats[symbol]['last_price']
                        print(f"     {symbol}: {count:,} ticks | ${price:.2f}")
    
    def start(self):
        """Démarre le collecteur"""
        print("\n" + "="*80)
        print("🚀 COLLECTEUR HAUTE FRÉQUENCE - SQLITE")
        print("="*80)
        print(f"📈 Symboles: {len(self.symbols)}")
        print(f"⚡ Threads: {self.num_threads}")
        print(f"⏱️  Intervalle: {self.update_interval_s}s")
        print(f"💾 Base: {self.db_file}")
        print("="*80)
        print("📢 Objectif: Collecter MAX de données pour améliorer l'accuracy IA")
        print("="*80 + "\n")
        
        self.running = True
        self.start_time = time.time()
        
        # Préparer les batches
        batch_size = len(self.symbols) // self.num_threads + 1
        symbol_batches = [
            self.symbols[i:i + batch_size]
            for i in range(0, len(self.symbols), batch_size)
        ]
        
        # Démarrer les threads
        threads = []
        for idx, batch in enumerate(symbol_batches):
            thread = Thread(target=self._thread_worker, args=(idx, batch), daemon=True)
            thread.start()
            threads.append(thread)
            print(f"✅ Thread {idx} démarré: {len(batch)} symboles")
        
        # Démarrer le writer DB
        db_thread = Thread(target=self._db_writer, daemon=True)
        db_thread.start()
        
        # Démarrer le monitor stats
        stats_thread = Thread(target=self._stats_monitor, daemon=True)
        stats_thread.start()
        
        print("\n🎯 Collecte en cours... Appuyez sur Ctrl+C pour arrêter")
        print("💡 Laissez tourner 1-2 heures pour collecter suffisamment de données")
        
        try:
            # Boucle principale
            while True:
                time.sleep(1)
                
                # Sauvegarde auto toutes les 5 minutes
                if int(time.time()) % 300 == 0:
                    print(f"\n💾 Checkpoint: {self.total_ticks:,} ticks collectés")
                    
        except KeyboardInterrupt:
            print("\n\n🛑 Arrêt demandé...")
            self.running = False
            
            # Attendre les threads
            print("⏳ Arrêt des threads...")
            for thread in threads:
                thread.join(timeout=3)
            db_thread.join(timeout=3)
            stats_thread.join(timeout=3)
            
            # Stats finales
            elapsed = time.time() - self.start_time
            rate = self.total_ticks / elapsed if elapsed > 0 else 0
            
            print("\n" + "="*80)
            print("📊 COLLECTE TERMINÉE")
            print("="*80)
            print(f"⏱️  Durée totale: {elapsed:.0f}s ({elapsed/3600:.1f}h)")
            print(f"📈 Ticks collectés: {self.total_ticks:,}")
            print(f"⚡ Taux moyen: {rate:.1f} ticks/s")
            
            # Compter les enregistrements en base
            try:
                conn = sqlite3.connect(self.db_file)
                total_records = conn.execute("SELECT COUNT(*) FROM market_data").fetchone()[0]
                hourly_records = conn.execute("SELECT COUNT(*) FROM hourly_data").fetchone()[0]
                conn.close()
                
                print(f"💾 Enregistrements DB: {total_records:,}")
                print(f"🕐 Données horaires: {hourly_records:,}")
                
            except:
                pass
            
            print(f"\n🎯 DONNÉES PRÊTES POUR L'ENTRAÎNEMENT IA!")
            print(f"   Lancez: python ai_training_deep_learning.py")
            print("="*80)


def main():
    """Fonction principale"""
    collector = HighVolumeDataCollector()
    collector.start()


if __name__ == "__main__":
    main()