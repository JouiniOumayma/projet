# AI Module - VERSION CORRIGEE
# ============================================================================
# Module d'intelligence artificielle pour le trading
# Imports lazy pour eviter de charger torch/ray au demarrage
# ============================================================================

import numpy as np
import pandas as pd

# Imports directs (légers) - CORRIGE: ajouter numpy et pandas
from .model_manager import ModelManager, get_model_status_summary, create_model_manager

# Imports lazy pour les modules lourds (torch, ray, etc.)
def _lazy_import_training():
    """Import lazy du module d'entrainement"""
    try:
        from .ai_training_deep_learning import (
            TrainingOrchestrator,
            LSTMTrainer,
            PPOTrainer,
            LSTMModel,
            TradingEnvironment,
            TrainingConfig,
            EnhancedLSTMTrainer,
            EnhancedLSTMModel,
            ImprovedTradingEnvironment,
            EnhancedTrainingOrchestrator
        )
        return {
            'TrainingOrchestrator': TrainingOrchestrator,
            'LSTMTrainer': LSTMTrainer,
            'PPOTrainer': PPOTrainer,
            'LSTMModel': LSTMModel,
            'TradingEnvironment': TradingEnvironment,
            'TrainingConfig': TrainingConfig,
            'EnhancedLSTMTrainer': EnhancedLSTMTrainer,
            'EnhancedLSTMModel': EnhancedLSTMModel,
            'ImprovedTradingEnvironment': ImprovedTradingEnvironment,
            'EnhancedTrainingOrchestrator': EnhancedTrainingOrchestrator
        }
    except ImportError as e:
        print(f"⚠️ Warning: Could not import training module: {e}")
        return {}

def _lazy_import_inference():
    """Import lazy du module d'inference"""
    try:
        from .model_inference import ModelInferenceManager, LSTMPredictor, PPOPredictor
        return {
            'ModelInferenceManager': ModelInferenceManager,
            'LSTMPredictor': LSTMPredictor,
            'PPOPredictor': PPOPredictor
        }
    except ImportError as e:
        print(f"⚠️ Warning: Could not import inference module: {e}")
        return {}

# Fonctions helper pour accéder aux modules lazy
def get_training_module():
    """Retourne le module d'entraînement"""
    return _lazy_import_training()

def get_inference_module():
    """Retourne le module d'inférence"""
    return _lazy_import_inference()

# Exports directs
__all__ = [
    'ModelManager',
    'get_model_status_summary',
    'create_model_manager',
    'get_training_module',
    'get_inference_module',
    'np',
    'pd'
]

# Variables globales accessibles
__version__ = "1.0.0"
__author__ = "Trading AI System"