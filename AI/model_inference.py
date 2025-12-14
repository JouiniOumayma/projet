# model_inference.py
# ============================================================================
# MODULE D'INFERENCE POUR LES MODELES ENTRAINES
# Charge et utilise les modeles LSTM et PPO pour faire des predictions
# ============================================================================

import torch
import numpy as np
import pandas as pd
import os
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler
import asyncio

from .model_manager import ModelManager
from data.data_layer import db
from .ai_training_deep_learning import LSTMModel, TradingEnvironment


class LSTMPredictor:
    """Classe pour faire des predictions avec un modele LSTM entraine"""
    
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.model = None
        self.scaler = StandardScaler()
        self.seq_length = 24  # Mise a jour pour correspondre au nouveau modele
        self.input_size = 7
        self.metadata = None
        self._load_model()
    
    def _load_model(self):
        """Charge le modele LSTM depuis le ModelManager"""
        model_manager = ModelManager()
        # Charger les metadonnees pour obtenir les parametres du modele
        metadata = model_manager.get_lstm_metadata(self.symbol)
        
        if metadata is None:
            raise ValueError(f"No trained LSTM model found for {self.symbol}")
        
        # Utiliser les parametres sauvegardes ou les valeurs par defaut
        hidden_size = metadata.get('metrics', {}).get('hidden_size', 128)
        num_layers = metadata.get('metrics', {}).get('num_layers', 3)
        
        # Creer le modele avec les bonnes dimensions
        model = LSTMModel(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=0.2
        )
        
        model_path = metadata['model_path']
        if not os.path.exists(model_path):
            raise ValueError(f"Model file not found: {model_path}")
        
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        self.model = model
        self.metadata = metadata
    
    def prepare_sequences(self, data: pd.DataFrame) -> np.ndarray:
        """Prepare les sequences pour la prediction"""
        features = ['open', 'high', 'low', 'close', 'volume']
        
        data_copy = data.copy()
        data_copy['returns'] = data_copy['close'].pct_change()
        data_copy['volatility'] = data_copy['returns'].rolling(window=5).std()
        data_copy = data_copy.ffill().bfill()
        
        feature_cols = features + ['returns', 'volatility']
        feature_data = data_copy[feature_cols].values
        
        # Utiliser le scaler du modele (normalement sauvegarde dans metadata)
        # Pour simplifier, on recalcule ici
        feature_data = self.scaler.fit_transform(feature_data)
        
        if len(feature_data) < self.seq_length:
            raise ValueError(f"Not enough data: need at least {self.seq_length} samples")
        
        # Prendre la derniere sequence
        sequence = feature_data[-self.seq_length:].reshape(1, self.seq_length, self.input_size)
        return sequence
    
    def predict(self, data: pd.DataFrame) -> Dict:
        """Fait une prediction de rendement"""
        try:
            sequence = self.prepare_sequences(data)
            sequence_tensor = torch.FloatTensor(sequence)
            
            with torch.no_grad():
                prediction = self.model(sequence_tensor).item()
            
            return {
                'symbol': self.symbol,
                'predicted_return': float(prediction),
                'prediction_direction': 'UP' if prediction > 0 else 'DOWN',
                'confidence': abs(prediction) * 100,  # Approximation
                'model_type': 'LSTM',
                'metadata': self.metadata
            }
        except Exception as e:
            return {
                'symbol': self.symbol,
                'error': str(e),
                'model_type': 'LSTM'
            }
    
    async def predict_from_database(self, days: int = 7) -> Dict:
        """Charge les donnees depuis la BD et fait une prediction"""
        await db.connect()
        data = await db.get_market_data(
            symbol=self.symbol,
            start_date=None,
            end_date=None,
            interval="1h",
            limit=days * 24
        )
        await db.close()
        
        if data.empty:
            return {
                'symbol': self.symbol,
                'error': 'No data available',
                'model_type': 'LSTM'
            }
        
        return self.predict(data)


class PPOPredictor:
    """Classe pour faire des predictions avec un modele PPO entraine"""
    
    def __init__(self, portfolio_name: str):
        self.portfolio_name = portfolio_name
        self.model = None
        self.metadata = None
        self._load_model()
    
    def _load_model(self):
        """Charge le modele PPO depuis le ModelManager"""
        from stable_baselines3 import PPO
        
        model_manager = ModelManager()
        result = model_manager.load_ppo_model(self.portfolio_name)
        
        if result is None:
            raise ValueError(f"No trained PPO model found for {self.portfolio_name}")
        
        self.model, self.metadata = result
    
    def predict_allocation(self, observation: np.ndarray) -> Dict:
        """Prediction d'allocation de portefeuille"""
        try:
            action, _ = self.model.predict(observation, deterministic=True)
            
            # Normaliser pour que la somme = 1
            action = action / (np.sum(action) + 1e-10)
            
            return {
                'portfolio': self.portfolio_name,
                'allocation': action.tolist(),
                'model_type': 'PPO',
                'metadata': self.metadata
            }
        except Exception as e:
            return {
                'portfolio': self.portfolio_name,
                'error': str(e),
                'model_type': 'PPO'
            }
    
    def predict_from_environment(self, env: TradingEnvironment) -> Dict:
        """Fait une prediction depuis un environnement"""
        obs, _ = env.reset()
        return self.predict_allocation(obs)


class ModelInferenceManager:
    """Gestionnaire centralise pour toutes les predictions"""
    
    def __init__(self):
        self.lstm_predictors = {}
        self.ppo_predictors = {}
        self.model_manager = ModelManager()
    
    def get_lstm_predictor(self, symbol: str) -> Optional[LSTMPredictor]:
        """Obtient ou cree un predictor LSTM pour un symbole"""
        if symbol not in self.lstm_predictors:
            try:
                self.lstm_predictors[symbol] = LSTMPredictor(symbol)
            except ValueError:
                return None
        return self.lstm_predictors.get(symbol)
    
    def get_ppo_predictor(self, portfolio_name: str) -> Optional[PPOPredictor]:
        """Obtient ou cree un predictor PPO pour un portefeuille"""
        if portfolio_name not in self.ppo_predictors:
            try:
                self.ppo_predictors[portfolio_name] = PPOPredictor(portfolio_name)
            except ValueError:
                return None
        return self.ppo_predictors.get(portfolio_name)
    
    async def predict_returns(self, symbols: List[str]) -> Dict[str, Dict]:
        """Prediction de rendements pour plusieurs symboles"""
        predictions = {}
        
        for symbol in symbols:
            predictor = self.get_lstm_predictor(symbol)
            if predictor:
                predictions[symbol] = await predictor.predict_from_database()
            else:
                predictions[symbol] = {
                    'symbol': symbol,
                    'error': 'No trained model available',
                    'model_type': 'LSTM'
                }
        
        return predictions
    
    def predict_portfolio_allocation(self, portfolio_name: str, observation: np.ndarray) -> Dict:
        """Prediction d'allocation de portefeuille"""
        predictor = self.get_ppo_predictor(portfolio_name)
        if predictor:
            return predictor.predict_allocation(observation)
        else:
            return {
                'portfolio': portfolio_name,
                'error': 'No trained model available',
                'model_type': 'PPO'
            }
    
    def get_available_models(self) -> Dict:
        """Retourne la liste des modeles disponibles"""
        status = self.model_manager.check_models_exist()
        return {
            'lstm_models': status['lstm_models'],
            'ppo_models': status['ppo_models'],
            'any_trained': status['any_trained']
        }


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

async def predict_all_returns(symbols: List[str]) -> Dict[str, Dict]:
    """Fonction helper pour predire les rendements de plusieurs symboles"""
    manager = ModelInferenceManager()
    return await manager.predict_returns(symbols)


def predict_portfolio_allocation(portfolio_name: str, observation: np.ndarray) -> Dict:
    """Fonction helper pour predire l'allocation de portefeuille"""
    manager = ModelInferenceManager()
    return manager.predict_portfolio_allocation(portfolio_name, observation)


# ============================================================================
# EXEMPLE D'UTILISATION
# ============================================================================

async def main():
    """Exemple d'utilisation"""
    print("\n" + "="*80)
    print("MODEL INFERENCE SYSTEM")
    print("="*80)
    
    manager = ModelInferenceManager()
    
    # Verifier les modeles disponibles
    available = manager.get_available_models()
    print(f"\nAvailable models:")
    print(f"  LSTM: {available['lstm_models']}")
    print(f"  PPO: {available['ppo_models']}")
    
    if not available['any_trained']:
        print("\nNo trained models found. Please train models first.")
        return
    
    # Predictions LSTM
    if available['lstm_models']:
        print(f"\nPredicting returns for: {available['lstm_models']}")
        predictions = await manager.predict_returns(available['lstm_models'][:3])
        
        for symbol, pred in predictions.items():
            if 'error' not in pred:
                print(f"\n{symbol}:")
                print(f"  Predicted Return: {pred['predicted_return']:.6f}")
                print(f"  Direction: {pred['prediction_direction']}")
                print(f"  Confidence: {pred['confidence']:.2f}%")
            else:
                print(f"\n{symbol}: {pred['error']}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    asyncio.run(main())

