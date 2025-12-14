# ai_training_deep_learning.py
# ============================================================================
# SYSTEME D'ENTRAINEMENT IA MODULAIRE - 100% PARALLELE AVEC RAY
# Classes modulaires avec split 80/20 train/test et calcul d'accuracy
# ============================================================================

import asyncio
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import time
import ray
from datetime import datetime, timedelta
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
import warnings
import argparse
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
warnings.filterwarnings('ignore')

from data.data_layer import db
from .model_manager import ModelManager

try:
    from stable_baselines3 import PPO
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    print("Install: pip install stable-baselines3 gymnasium")
    exit(1)

SYMBOLS = ["AAPL", "MSFT", "GOOGL", "NVDA", "BTC", "ETH", "QQQ", "SOL", "SPY"]


# ============================================================================
# CONFIGURATION
# ============================================================================

class TrainingConfig:
    """Configuration pour l'entrainement"""
    
    TRAIN_TEST_SPLIT = 0.8  # 80% train, 20% test
    
    CONFIGS = {
        'demo': {
            'timesteps': 3000,
            'n_steps': 64,
            'batch_size': 32,
            'n_epochs': 3,
            'eval_steps': 100,
            'description': 'Quick demo mode'
        },
        'production': {
            'timesteps': 50000,
            'n_steps': 2048,
            'batch_size': 64,
            'n_epochs': 10,
            'eval_steps': 1000,
            'description': 'Full production training'
        }
    }
    
    @classmethod
    def get_config(cls, mode: str = 'demo') -> Dict:
        return cls.CONFIGS.get(mode, cls.CONFIGS['demo'])


# ============================================================================
# DATA LOADER CLASS
# ============================================================================

class DataLoader:
    """Charge les donnees depuis la base de donnees"""
    
    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.data = None
    
    async def load_from_database(self, days_back: int = 365) -> pd.DataFrame:
        """Charge les donnees depuis TimescaleDB"""
        print("\nLoading data from TimescaleDB...")
        print("=" * 80)
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        print(f"Date range: {start_date.date()} to {end_date.date()}")
        print(f"Symbols: {', '.join(self.symbols)}\n")
        
        await db.connect()
        readiness = await db.check_training_readiness(self.symbols, min_days=20)
        
        print("Data Availability Check:")
        print("-" * 80)
        for symbol, info in readiness.items():
            status = "READY" if info['ready'] else "NOT READY"
            print(f"  {symbol:10} | {status} | Ticks: {info['total_ticks']:>6,} | Days: {info['data_days']:>3}")
        print("-" * 80 + "\n")
        
        all_data = []
        
        for symbol in self.symbols:
            if not readiness[symbol]['ready']:
                print(f"Skipping {symbol}: Insufficient data")
                continue
            
            print(f"Loading {symbol}...")
            data = await db.get_market_data(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                interval="1h"
            )
            
            if not data.empty:
                data['symbol'] = symbol
                all_data.append(data)
                print(f"   {symbol}: {len(data)} candles (OHLCV)")
            else:
                print(f"   {symbol}: No data available")
        
        await db.close()
        
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            print(f"\n{'='*80}")
            print(f"DATA LOADED SUCCESSFULLY")
            print(f"{'='*80}")
            print(f"Total rows: {len(combined):,}")
            print(f"Symbols: {len(combined['symbol'].unique())}")
            print(f"Date range: {combined['time'].min()} to {combined['time'].max()}")
            print(f"Columns: {', '.join(combined.columns)}")
            print(f"{'='*80}\n")
            self.data = combined
            return combined
        else:
            raise ValueError("No data loaded from database! Please run backfill first.")


# ============================================================================
# LSTM MODEL DEFINITION
# ============================================================================

class LSTMModel(nn.Module):
    """Modele LSTM ameliore pour prediction de rendements avec meilleure accuracy"""
    
    def __init__(self, input_size=7, hidden_size=128, num_layers=3, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM avec dropout
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        # Couche d'attention ou plusieurs couches fully connected
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        out, _ = self.lstm(x, (h0, c0))
        # Prendre la derniere sortie de la sequence
        out = out[:, -1, :]
        # Couches fully connected avec activation
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out


# ============================================================================
# LSTM TRAINER CLASS
# ============================================================================

class LSTMTrainer:
    """Entraine un modele LSTM avec split 80/20 et calcul d'accuracy"""
    
    def __init__(self, symbol: str, data: pd.DataFrame):
        self.symbol = symbol
        self.data = data[data['symbol'] == symbol].copy()
        self.model = None
        self.scaler = StandardScaler()
        self.seq_length = 24  # Augmente pour capturer plus de contexte temporel
        self.input_size = 7
    
    def prepare_sequences(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare les sequences pour l'entrainement LSTM avec features ameliorees"""
        features = ['open', 'high', 'low', 'close', 'volume']
        
        missing = [f for f in features if f not in self.data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        
        data_copy = self.data.copy()
        
        # Features techniques ameliorees
        data_copy['returns'] = data_copy['close'].pct_change()
        data_copy['volatility'] = data_copy['returns'].rolling(window=5).std()
        
        # Ajouter des indicateurs techniques supplementaires
        # RSI-like indicator (simplified)
        delta = data_copy['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        data_copy['rsi'] = 100 - (100 / (1 + rs))
        
        # Moving averages
        data_copy['sma_5'] = data_copy['close'].rolling(window=5).mean()
        data_copy['sma_10'] = data_copy['close'].rolling(window=10).mean()
        
        # Normaliser les nouvelles features
        data_copy = data_copy.ffill().bfill()
        
        # Utiliser les features de base + returns + volatility (garder input_size=7 pour compatibilite)
        feature_cols = features + ['returns', 'volatility']
        feature_data = data_copy[feature_cols].values
        
        feature_data = self.scaler.fit_transform(feature_data)
        
        X, y = [], []
        for i in range(len(feature_data) - self.seq_length):
            X.append(feature_data[i:i+self.seq_length])
            y.append(data_copy['returns'].iloc[i+self.seq_length])
        
        return np.array(X), np.array(y)
    
    def train_test_split(self, X: np.ndarray, y: np.ndarray) -> Tuple:
        """Split 80/20 train/test"""
        split_idx = int(len(X) * TrainingConfig.TRAIN_TEST_SPLIT)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        return X_train, X_test, y_train, y_test
    
    def calculate_accuracy_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Calcule les metriques d'accuracy"""
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Accuracy directionnelle (prediction de la direction)
        direction_true = np.sign(y_true)
        direction_pred = np.sign(y_pred)
        direction_accuracy = np.mean(direction_true == direction_pred) * 100
        
        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'r2_score': float(r2),
            'direction_accuracy': float(direction_accuracy)
        }
    
    def train(self, epochs: int = 50, batch_size: int = 64, lr: float = 0.0005) -> Dict:
        """Entraine le modele LSTM"""
        if len(self.data) < 50:
            return {
                'status': 'failed',
                'reason': 'insufficient_data',
                'symbol': self.symbol
            }
        
        try:
            X, y = self.prepare_sequences()
            
            if len(X) < 20:
                return {
                    'status': 'failed',
                    'reason': 'insufficient_sequences',
                    'symbol': self.symbol
                }
            
            X_train, X_test, y_train, y_test = self.train_test_split(X, y)
            
            print(f"   {self.symbol}: Train={len(X_train)}, Test={len(X_test)} (80/20 split)")
            
            X_train_t = torch.FloatTensor(X_train)
            y_train_t = torch.FloatTensor(y_train).reshape(-1, 1)
            X_test_t = torch.FloatTensor(X_test)
            y_test_t = torch.FloatTensor(y_test).reshape(-1, 1)
            
            train_dataset = TensorDataset(X_train_t, y_train_t)
            train_loader = torch.utils.data.DataLoader(
                train_dataset, 
                batch_size=batch_size, 
                shuffle=True
            )
            
            # Modele ameliore avec plus de capacite
            self.model = LSTMModel(
                input_size=self.input_size, 
                hidden_size=128,  # Augmente de 32 a 128
                num_layers=3,     # Augmente de 2 a 3
                dropout=0.2
            )
            criterion = nn.MSELoss()
            # Optimiseur avec weight decay pour regularisation
            optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
            # Learning rate scheduler pour ajustement dynamique
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=5, verbose=False
            )
            
            # Early stopping pour eviter le sur-apprentissage
            best_loss = float('inf')
            patience_counter = 0
            patience = 10
            
            self.model.train()
            for epoch in range(epochs):
                total_loss = 0
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    # Gradient clipping pour stabilite
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(train_loader)
                scheduler.step(avg_loss)
                
                # Early stopping
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break
            
            # Evaluation sur le train set
            self.model.eval()
            with torch.no_grad():
                y_pred_train = self.model(X_train_t).numpy().flatten()
                train_metrics = self.calculate_accuracy_metrics(y_train, y_pred_train)
            
            # Evaluation sur le test set
            with torch.no_grad():
                y_pred_test = self.model(X_test_t).numpy().flatten()
                test_metrics = self.calculate_accuracy_metrics(y_test, y_pred_test)
            
            return {
                'status': 'success',
                'symbol': self.symbol,
                'model_type': 'LSTM',
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'epochs': epochs
            }
            
        except Exception as e:
            return {
                'status': 'failed',
                'reason': str(e)[:100],
                'symbol': self.symbol
            }


# ============================================================================
# TRADING ENVIRONMENT FOR PPO
# ============================================================================

class TradingEnvironment(gym.Env):
    """Environnement de trading pour PPO"""
    
    def __init__(self, data: pd.DataFrame, config: Dict, train_mode: bool = True):
        super(TradingEnvironment, self).__init__()
        
        self.config = config
        self.initial_balance = 10000
        self.train_mode = train_mode
        
        self.symbols = sorted(data['symbol'].unique())
        n_symbols = len(self.symbols)
        
        self.data_by_symbol = {}
        min_length = float('inf')
        
        for symbol in self.symbols:
            symbol_df = data[data['symbol'] == symbol].copy()
            symbol_df = symbol_df.sort_values('time').reset_index(drop=True)
            self.data_by_symbol[symbol] = symbol_df
            min_length = min(min_length, len(symbol_df))
        
        # Split 80/20 pour train/test
        split_idx = int(min_length * TrainingConfig.TRAIN_TEST_SPLIT)
        
        if train_mode:
            self.max_steps = min(split_idx - 1, config.get('eval_steps', 1000) * 10)
        else:
            self.max_steps = min(min_length - split_idx - 1, config.get('eval_steps', 1000))
            self.start_step = split_idx
        
        self.current_step = 0
        
        self.action_space = spaces.Box(
            low=0, high=1, 
            shape=(n_symbols,), 
            dtype=np.float32
        )
        
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(n_symbols * 5,), 
            dtype=np.float32
        )
        
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if not self.train_mode:
            self.current_step = self.start_step
        else:
            self.current_step = 0
        self.portfolio_value = self.initial_balance
        self.portfolio_history = [self.initial_balance]
        self.holdings = {symbol: 0 for symbol in self.symbols}
        
        obs = self._get_observation()
        return obs, {}
    
    def _get_observation(self):
        """Obtient l'etat actuel du marche"""
        obs = []
        
        for symbol in self.symbols:
            try:
                symbol_data = self.data_by_symbol[symbol].iloc[self.current_step]
                obs.extend([
                    float(symbol_data['open']) / 100,
                    float(symbol_data['high']) / 100,
                    float(symbol_data['low']) / 100,
                    float(symbol_data['close']) / 100,
                    float(symbol_data['volume']) / 1e9
                ])
            except IndexError:
                obs.extend([1.0, 1.0, 1.0, 1.0, 0.0])
        
        return np.array(obs, dtype=np.float32)
    
    def step(self, action):
        action = action / (np.sum(action) + 1e-10)
        cash = self.portfolio_value
        
        for i, symbol in enumerate(self.symbols):
            allocation = action[i]
            try:
                symbol_data = self.data_by_symbol[symbol].iloc[self.current_step]
                price = float(symbol_data['close'])
                target_value = cash * allocation
                self.holdings[symbol] = target_value / price if price > 0 else 0
            except (IndexError, KeyError):
                pass
        
        self.current_step += 1
        
        new_value = 0
        for symbol in self.symbols:
            if self.current_step < len(self.data_by_symbol[symbol]):
                try:
                    symbol_data = self.data_by_symbol[symbol].iloc[self.current_step]
                    price = float(symbol_data['close'])
                    new_value += self.holdings[symbol] * price
                except (IndexError, KeyError):
                    if len(self.portfolio_history) > 0:
                        new_value += self.portfolio_history[-1] / len(self.symbols)
        
        if new_value <= 0:
            new_value = self.portfolio_value
        
        self.portfolio_value = new_value
        self.portfolio_history.append(self.portfolio_value)
        
        if len(self.portfolio_history) >= 2 and self.portfolio_history[-2] > 0:
            reward = (self.portfolio_value - self.portfolio_history[-2]) / self.portfolio_history[-2]
        else:
            reward = 0.0
        
        done = self.current_step >= self.max_steps - 1
        
        obs = self._get_observation()
        
        return obs, reward, done, False, {}


# ============================================================================
# PPO TRAINER CLASS
# ============================================================================

class PPOTrainer:
    """Entraine un agent PPO avec split 80/20 et calcul d'accuracy"""
    
    def __init__(self, portfolio_name: str, data: pd.DataFrame, mode: str = 'demo'):
        self.portfolio_name = portfolio_name
        self.data = data
        self.mode = mode
        self.config = TrainingConfig.get_config(mode)
        self.model = None
    
    def calculate_accuracy_metrics(self, env: TradingEnvironment) -> Dict:
        """Calcule les metriques d'accuracy pour PPO"""
        if len(env.portfolio_history) < 2:
            return {
                'roi': 0.0,
                'sharpe_ratio': 0.0,
                'final_value': env.initial_balance,
                'total_return': 0.0,
                'max_drawdown': 0.0,
                'win_rate': 0.0
            }
        
        final_value = env.portfolio_value
        roi = (final_value - env.initial_balance) / env.initial_balance
        
        returns = np.diff(env.portfolio_history) / (np.array(env.portfolio_history[:-1]) + 1e-10)
        
        if len(returns) > 0 and np.std(returns) > 1e-10:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)
        else:
            sharpe = 0.0
        
        equity_curve = np.array(env.portfolio_history)
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        max_drawdown = float(np.min(drawdown))
        
        positive_returns = np.sum(returns > 0)
        win_rate = (positive_returns / len(returns) * 100) if len(returns) > 0 else 0.0
        
        return {
            'roi': float(roi),
            'sharpe_ratio': float(sharpe),
            'final_value': float(final_value),
            'total_return': float(roi * 100),
            'max_drawdown': float(max_drawdown * 100),
            'win_rate': float(win_rate)
        }
    
    def train(self) -> Dict:
        """Entraine le modele PPO"""
        try:
            # Environnement d'entrainement (80%)
            train_env = TradingEnvironment(self.data, self.config, train_mode=True)
            
            self.model = PPO(
                "MlpPolicy",
                train_env,
                learning_rate=3e-4,
                n_steps=self.config['n_steps'],
                batch_size=self.config['batch_size'],
                n_epochs=self.config['n_epochs'],
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                verbose=0,
                device='cpu'
            )
            
            print(f"   Training on {train_env.max_steps} steps (80% of data)")
            
            if self.mode == 'production':
                steps_per_iteration = 10000
                total_iterations = self.config['timesteps'] // steps_per_iteration
                
                for i in range(total_iterations):
                    try:
                        self.model.learn(
                            total_timesteps=steps_per_iteration, 
                            progress_bar=False, 
                            reset_num_timesteps=False
                        )
                        progress = (i + 1) * steps_per_iteration
                        print(f"   Progress: {progress:,}/{self.config['timesteps']:,} steps ({(i+1)*100//total_iterations}%)")
                    except Exception as e:
                        print(f"   Warning during training iteration {i+1}: {str(e)[:100]}")
                        break
            else:
                self.model.learn(total_timesteps=self.config['timesteps'], progress_bar=False)
            
            # Evaluation sur le test set (20%)
            test_env = TradingEnvironment(self.data, self.config, train_mode=False)
            print(f"   Testing on {test_env.max_steps} steps (20% of data)")
            
            obs, _ = test_env.reset()
            total_reward = 0
            done = False
            steps = 0
            max_eval_steps = min(self.config['eval_steps'], test_env.max_steps)
            
            while not done and steps < max_eval_steps:
                try:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, done, _, _ = test_env.step(action)
                    total_reward += reward
                    steps += 1
                except Exception as e:
                    print(f"   Evaluation step {steps} failed: {str(e)[:50]}")
                    break
            
            # Calcul des metriques d'accuracy
            train_metrics = self.calculate_accuracy_metrics(train_env)
            test_metrics = self.calculate_accuracy_metrics(test_env)
            
            return {
                'status': 'success',
                'portfolio': self.portfolio_name,
                'model_type': 'PPO',
                'mode': self.mode,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'training_time': 0,  # Sera rempli par le worker
                'timesteps': self.config['timesteps'],
                'eval_steps': steps
            }
            
        except Exception as e:
            return {
                'status': 'failed',
                'reason': str(e)[:150],
                'portfolio': self.portfolio_name
            }


# ============================================================================
# RAY REMOTE TRAINING FUNCTIONS
# ============================================================================

@ray.remote(num_cpus=1)
def train_lstm_remote(data: pd.DataFrame, symbol: str) -> Dict:
    """Fonction Ray remote pour entrainer LSTM en parallele"""
    import os
    worker_id = os.getpid()
    
    print(f"\n[Worker {worker_id}] Training LSTM for: {symbol}")
    start_time = time.time()
    
    trainer = LSTMTrainer(symbol, data)
    result = trainer.train(epochs=50, batch_size=64, lr=0.0005)
    
    elapsed = time.time() - start_time
    result['training_time'] = elapsed
    
    if result['status'] == 'success':
        try:
            model_manager = ModelManager()
            # Sauvegarder les metriques de train ET test
            metrics = {
                'train_mae': result['train_metrics']['mae'],
                'test_mae': result['test_metrics']['mae'],
                'train_mse': result['train_metrics']['mse'],
                'test_mse': result['test_metrics']['mse'],
                'train_rmse': result['train_metrics']['rmse'],
                'test_rmse': result['test_metrics']['rmse'],
                'train_r2_score': result['train_metrics']['r2_score'],
                'test_r2_score': result['test_metrics']['r2_score'],
                'train_direction_accuracy': result['train_metrics']['direction_accuracy'],
                'test_direction_accuracy': result['test_metrics']['direction_accuracy'],
                'training_time': elapsed,
                'train_samples': result['train_samples'],
                'test_samples': result['test_samples'],
                'epochs': result['epochs'],
                'input_size': 7,
                'hidden_size': 128,
                'num_layers': 3
            }
            
            model_path = model_manager.save_lstm_model(trainer.model, symbol, metrics)
            result['saved'] = True
            result['model_path'] = model_path
            print(f"[Worker {worker_id}] Model saved: {model_path}")
        except Exception as e:
            print(f"[Worker {worker_id}] Failed to save model: {str(e)[:50]}")
            result['saved'] = False
        
        print(f"[Worker {worker_id}] LSTM {symbol} complete | Test MAE: {result['test_metrics']['mae']:.6f} | "
              f"Test Direction Accuracy: {result['test_metrics']['direction_accuracy']:.2f}% | {elapsed:.2f}s")
    else:
        print(f"[Worker {worker_id}] LSTM {symbol} failed: {result.get('reason', 'unknown')}")
    
    return result


@ray.remote(num_cpus=1)
def train_ppo_remote(data: pd.DataFrame, portfolio_name: str, mode: str = 'demo') -> Dict:
    """Fonction Ray remote pour entrainer PPO en parallele"""
    import os
    worker_id = os.getpid()
    
    print(f"\n[Worker {worker_id}] Training PPO for: {portfolio_name}")
    print(f"   MODE: {mode.upper()}")
    print(f"   Config: {TrainingConfig.get_config(mode)['description']}")
    print(f"   Timesteps: {TrainingConfig.get_config(mode)['timesteps']:,}")
    
    start_time = time.time()
    
    trainer = PPOTrainer(portfolio_name, data, mode)
    result = trainer.train()
    
    elapsed = time.time() - start_time
    result['training_time'] = elapsed
    
    if result['status'] == 'success':
        try:
            model_manager = ModelManager()
            metrics = {
                'train_roi': result['train_metrics']['roi'],
                'test_roi': result['test_metrics']['roi'],
                'train_sharpe': result['train_metrics']['sharpe_ratio'],
                'test_sharpe': result['test_metrics']['sharpe_ratio'],
                'test_win_rate': result['test_metrics']['win_rate'],
                'test_max_drawdown': result['test_metrics']['max_drawdown'],
                'training_time': elapsed,
                'timesteps': result['timesteps'],
                'mode': mode,
                'eval_steps': result['eval_steps']
            }
            
            model_path = model_manager.save_ppo_model(trainer.model, portfolio_name, metrics)
            result['saved'] = True
            result['model_path'] = model_path
            print(f"[Worker {worker_id}] Model saved: {model_path}")
        except Exception as e:
            print(f"[Worker {worker_id}] Failed to save model: {str(e)[:50]}")
            result['saved'] = False
        
        print(f"[Worker {worker_id}] PPO {portfolio_name} complete | "
              f"Test ROI: {result['test_metrics']['roi']:.2%} | "
              f"Test Sharpe: {result['test_metrics']['sharpe_ratio']:.3f} | "
              f"Test Win Rate: {result['test_metrics']['win_rate']:.2f}% | {elapsed:.2f}s")
    else:
        print(f"[Worker {worker_id}] PPO {portfolio_name} failed: {result.get('reason', 'unknown')}")
    
    return result


# ============================================================================
# TRAINING ORCHESTRATOR
# ============================================================================

class TrainingOrchestrator:
    """Orchestre l'entrainement parallele de tous les modeles"""
    
    def __init__(self, symbols: List[str], mode: str = 'demo'):
        self.symbols = symbols
        self.mode = mode
        self.config = TrainingConfig.get_config(mode)
    
    async def load_data(self, days_back: int = 365) -> pd.DataFrame:
        """Charge les donnees depuis la base"""
        loader = DataLoader(self.symbols)
        return await loader.load_from_database(days_back)
    
    def train_all_models(self, dataset: pd.DataFrame) -> Tuple[List[Dict], float]:
        """Entraine tous les modeles en parallele"""
        print(f"\n{'='*80}")
        print(f"RAY DISTRIBUTED DEEP LEARNING TRAINING")
        print(f"{'='*80}")
        print(f"MODE: {self.mode.upper()} - {self.config['description']}")
        print(f"Models: LSTM (Return Prediction) + PPO (Portfolio Optimization)")
        print(f"Symbols: {len(dataset['symbol'].unique())}")
        print(f"Train/Test Split: 80/20")
        print(f"PPO Timesteps: {self.config['timesteps']:,}")
        print(f"Strategy: Parallel training across Ray workers")
        print(f"{'='*80}\n")
        
        start_time = time.time()
        ray_futures = []
        
        print("Submitting LSTM tasks...")
        for symbol in self.symbols:
            future = train_lstm_remote.remote(dataset, symbol)
            ray_futures.append(future)
        
        print(f"Submitting PPO tasks ({self.mode} mode: {self.config['timesteps']:,} steps)...")
        # Entrainer les deux portfolios
        future1 = train_ppo_remote.remote(dataset, "Tech_Portfolio", self.mode)
        ray_futures.append(future1)
        future2 = train_ppo_remote.remote(dataset, "GlobalPortfolio", self.mode)
        ray_futures.append(future2)
        
        print(f"\nAll {len(ray_futures)} tasks submitted to Ray cluster!")
        print("Waiting for all models to complete training...\n")
        
        if self.mode == 'production':
            print("Production mode: This will take 5-15 minutes...")
            print("Expected PPO training time: ~10-12 minutes\n")
        
        results = ray.get(ray_futures, timeout=900)
        total_time = time.time() - start_time
        
        try:
            model_manager = ModelManager()
            summary_path = model_manager.save_training_summary(results, total_time)
            print(f"\nTraining summary saved: {summary_path}")
        except Exception as e:
            print(f"\nFailed to save training summary: {str(e)[:100]}")
        
        return results, total_time
    
    def display_results(self, results: List[Dict], total_time: float):
        """Affiche les resultats avec accuracy"""
        print(f"\n{'='*80}")
        print(f"DEEP LEARNING TRAINING RESULTS")
        print(f"{'='*80}\n")
        
        lstm_results = [r for r in results if r.get('model_type') == 'LSTM']
        ppo_results = [r for r in results if r.get('model_type') == 'PPO']
        
        lstm_success = [r for r in lstm_results if r.get('status') == 'success']
        lstm_failed = [r for r in lstm_results if r.get('status') != 'success']
        
        print("1. LSTM MODELS (Return Prediction) - 80/20 Split:")
        print("-" * 80)
        
        if lstm_success:
            for r in lstm_success:
                saved_status = "SAVED" if r.get('saved') else "NOT SAVED"
                train_metrics = r.get('train_metrics', {})
                test_metrics = r.get('test_metrics', {})
                print(f"   {r['symbol']:10} | Status: {saved_status}")
                print(f"      Train samples: {r.get('train_samples', 0)} | Test samples: {r.get('test_samples', 0)}")
                print(f"      TRAIN SET (80%):")
                print(f"         MAE: {train_metrics.get('mae', 0):.6f} | RMSE: {train_metrics.get('rmse', 0):.6f}")
                print(f"         R2 Score: {train_metrics.get('r2_score', 0):.4f}")
                print(f"         Direction Accuracy: {train_metrics.get('direction_accuracy', 0):.2f}%")
                print(f"      TEST SET (20%):")
                print(f"         MAE: {test_metrics.get('mae', 0):.6f} | RMSE: {test_metrics.get('rmse', 0):.6f}")
                print(f"         R2 Score: {test_metrics.get('r2_score', 0):.4f}")
                print(f"         Direction Accuracy: {test_metrics.get('direction_accuracy', 0):.2f}%")
                print(f"      Training Time: {r.get('training_time', 0):.2f}s")
                print()
        
        if lstm_failed:
            print(f"   Failed Models:")
            for r in lstm_failed:
                reason = r.get('reason', 'unknown')
                print(f"   {r.get('symbol', 'UNKNOWN'):10} | Reason: {reason}")
        
        print("\n2. DEEP REINFORCEMENT LEARNING (Portfolio Optimization) - 80/20 Split:")
        print("-" * 80)
        
        for r in ppo_results:
            if r.get('status') == 'success':
                mode_info = f"[{r.get('mode', 'UNKNOWN').upper()} MODE]"
                saved_status = "SAVED" if r.get('saved') else "NOT SAVED"
                train_metrics = r.get('train_metrics', {})
                test_metrics = r.get('test_metrics', {})
                
                print(f"   {r.get('portfolio', 'UNKNOWN'):20} {mode_info} | Status: {saved_status}")
                print(f"      TRAIN SET (80%):")
                print(f"         ROI: {train_metrics.get('roi', 0):+.2%}")
                print(f"         Sharpe Ratio: {train_metrics.get('sharpe_ratio', 0):.3f}")
                print(f"      TEST SET (20%):")
                print(f"         ROI: {test_metrics.get('roi', 0):+.2%}")
                print(f"         Sharpe Ratio: {test_metrics.get('sharpe_ratio', 0):.3f}")
                print(f"         Win Rate: {test_metrics.get('win_rate', 0):.2f}%")
                print(f"         Max Drawdown: {test_metrics.get('max_drawdown', 0):.2f}%")
                print(f"      Training Time: {r.get('training_time', 0):.2f}s")
                print(f"      Timesteps: {r.get('timesteps', 0):,}")
                print()
            else:
                reason = r.get('reason', 'unknown')
                print(f"   {r.get('portfolio', 'UNKNOWN'):20} | Reason: {reason}")
        
        success_count = len([r for r in results if r.get('status') == 'success'])
        saved_count = len([r for r in results if r.get('saved')])
        
        print(f"{'='*80}")
        print(f"TOTAL TRAINING TIME: {total_time:.2f}s ({total_time/60:.1f} min)")
        print(f"Successfully trained: {success_count}/{len(results)} models")
        print(f"Successfully saved: {saved_count}/{success_count} models")
        if success_count > 0:
            print(f"Average time per model: {total_time/success_count:.2f}s")
        print(f"{'='*80}\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Point d'entree principal"""
    parser = argparse.ArgumentParser(description='Train AI models for trading')
    parser.add_argument('--mode', type=str, default='demo', choices=['demo', 'production'],
                       help='Training mode: demo (fast) or production (full)')
    parser.add_argument('--days', type=int, default=90,
                       help='Number of days of historical data to use (default: 90)')
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("AI TRAINING SYSTEM - TIMESCALEDB INTEGRATION")
    print("="*80)
    print(f"Mode: {args.mode.upper()}")
    print(f"Historical data: {args.days} days")
    print(f"Symbols: {', '.join(SYMBOLS)}")
    print(f"Train/Test Split: 80/20")
    print("="*80 + "\n")
    
    if not ray.is_initialized():
        print("Initializing Ray cluster...")
        ray.init(ignore_reinit_error=True, num_cpus=4)
        print("Ray initialized\n")
    
    orchestrator = TrainingOrchestrator(SYMBOLS, mode=args.mode)
    
    print("Loading data from PostgreSQL/TimescaleDB...")
    dataset = asyncio.run(orchestrator.load_data(days_back=args.days))
    
    if dataset.empty:
        print("No data available. Please run data collection first!")
        print("\nRun these commands first:")
        print("   1. python backfill_hybrid.py")
        print("   2. python stream_realtime_parallel.py")
        print("   3. python ai_training_deep_learning.py")
        return
    
    print(f"Dataset ready: {len(dataset)} rows\n")
    
    results, total_time = orchestrator.train_all_models(dataset)
    orchestrator.display_results(results, total_time)
    
    ray.shutdown()
    print("\nTraining complete! Models saved in trained_models/")


# ============================================================================
# FUNCTIONS WRAPPER POUR COMPATIBILITE
# ============================================================================

async def prepare_deep_learning_dataset(symbols: List[str], days: int = 180) -> pd.DataFrame:
    """Fonction wrapper pour compatibilite avec les anciens scripts"""
    loader = DataLoader(symbols)
    return await loader.load_from_database(days_back=days)


def train_all_models_distributed(dataset: pd.DataFrame, mode: str = 'demo') -> Tuple[List[Dict], float]:
    """Fonction wrapper pour compatibilite avec les anciens scripts"""
    symbols = dataset['symbol'].unique().tolist()
    orchestrator = TrainingOrchestrator(symbols, mode=mode)
    return orchestrator.train_all_models(dataset)


def display_results(results: List[Dict], total_time: float):
    """Fonction wrapper pour compatibilite avec les anciens scripts"""
    symbols = [r.get('symbol', 'UNKNOWN') for r in results if r.get('model_type') == 'LSTM']
    if not symbols:
        symbols = ['AAPL', 'MSFT', 'GOOGL', 'NVDA']  # Default
    orchestrator = TrainingOrchestrator(symbols, mode='demo')
    orchestrator.display_results(results, total_time)


if __name__ == "__main__":
    main()
