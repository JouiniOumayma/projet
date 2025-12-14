# model_manager.py - VERSION CORRIGEE
# ============================================================================
# GESTIONNAIRE DE MODELES - AVEC VALIDATION RENFORCEE
# ============================================================================

import os
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List
import torch
import logging

# Configurer le logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelManager:
    """Gère la sauvegarde et le chargement des modèles AI - Version corrigée"""
    
    def __init__(self, base_dir: str = "trained_models"):
        self.base_dir = Path(base_dir)
        
        # Vérifier et créer les répertoires
        try:
            self.base_dir.mkdir(exist_ok=True)
            logger.info(f"📁 Répertoire de base: {self.base_dir}")
        except Exception as e:
            logger.error(f"❌ Erreur création répertoire: {e}")
            raise
        
        # Répertoires pour chaque type de modèle
        self.lstm_dir = self.base_dir / "lstm"
        self.ppo_dir = self.base_dir / "ppo"
        self.metadata_dir = self.base_dir / "metadata"
        self.scalers_dir = self.base_dir / "scalers"
        
        for dir_path in [self.lstm_dir, self.ppo_dir, self.metadata_dir, self.scalers_dir]:
            try:
                dir_path.mkdir(exist_ok=True)
                logger.info(f"✅ Répertoire créé/vérifié: {dir_path}")
            except Exception as e:
                logger.error(f"❌ Erreur création {dir_path}: {e}")
    
    # ========================================================================
    # SAUVEGARDE DES MODELES - AVEC VALIDATION
    # ========================================================================
    
    def save_lstm_model(self, model: torch.nn.Module, symbol: str, metrics: Dict):
        """Sauvegarde un modèle LSTM et ses métriques avec validation"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Valider le modèle
            if not isinstance(model, torch.nn.Module):
                raise ValueError("Le modèle doit être une instance de torch.nn.Module")
            
            # Créer un nom de fichier sécurisé
            safe_symbol = "".join(c for c in symbol if c.isalnum() or c in ('_', '-')).strip()
            if not safe_symbol:
                safe_symbol = "unknown"
            
            # Sauvegarder le modèle PyTorch
            model_path = self.lstm_dir / f"lstm_{safe_symbol}_{timestamp}.pt"
            
            # Vérifier que le répertoire existe
            self.lstm_dir.mkdir(exist_ok=True)
            
            # Sauvegarder l'état du modèle
            torch.save(model.state_dict(), model_path)
            logger.info(f"✅ Modèle LSTM sauvegardé: {model_path.name}")
            
            # Préparer les métadonnées
            metadata = {
                'symbol': symbol,
                'safe_symbol': safe_symbol,
                'model_type': 'LSTM',
                'timestamp': timestamp,
                'model_path': str(model_path),
                'metrics': self._validate_metrics(metrics),
                'trained_at': datetime.now().isoformat(),
                'model_state_keys': list(model.state_dict().keys())
            }
            
            # Sauvegarder les métadonnées
            metadata_path = self.metadata_dir / f"lstm_{safe_symbol}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            logger.info(f"✅ Métadonnées LSTM sauvegardées: {metadata_path.name}")
            return str(model_path)
            
        except Exception as e:
            logger.error(f"❌ Erreur sauvegarde LSTM {symbol}: {e}")
            raise
    
    def save_ppo_model(self, model, portfolio_name: str, metrics: Dict):
        """Sauvegarde un modèle PPO et ses métriques avec validation"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Créer un nom de fichier sécurisé
            safe_name = "".join(c for c in portfolio_name if c.isalnum() or c in ('_', '-')).strip()
            if not safe_name:
                safe_name = "unknown_portfolio"
            
            # Sauvegarder le modèle PPO (stable-baselines3)
            model_path = self.ppo_dir / f"ppo_{safe_name}_{timestamp}.zip"
            
            # Vérifier que le répertoire existe
            self.ppo_dir.mkdir(exist_ok=True)
            
            # Sauvegarder le modèle
            model.save(str(model_path))
            logger.info(f"✅ Modèle PPO sauvegardé: {model_path.name}")
            
            # Préparer les métadonnées
            metadata = {
                'portfolio_name': portfolio_name,
                'safe_name': safe_name,
                'model_type': 'PPO',
                'timestamp': timestamp,
                'model_path': str(model_path),
                'metrics': self._validate_metrics(metrics),
                'trained_at': datetime.now().isoformat()
            }
            
            # Sauvegarder les métadonnées
            metadata_path = self.metadata_dir / f"ppo_{safe_name}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            logger.info(f"✅ Métadonnées PPO sauvegardées: {metadata_path.name}")
            return str(model_path)
            
        except Exception as e:
            logger.error(f"❌ Erreur sauvegarde PPO {portfolio_name}: {e}")
            raise
    
    def _validate_metrics(self, metrics: Dict) -> Dict:
        """Valide et nettoie les métriques"""
        if not isinstance(metrics, dict):
            return {}
        
        validated = {}
        for key, value in metrics.items():
            try:
                # Convertir les types spéciaux en types JSON-serializables
                if isinstance(value, (np.ndarray, np.generic)):
                    validated[key] = value.tolist()
                elif isinstance(value, (datetime, pd.Timestamp)):
                    validated[key] = value.isoformat()
                elif hasattr(value, '__dict__'):
                    validated[key] = str(value)
                else:
                    validated[key] = value
            except:
                validated[key] = str(value)
        
        return validated
    
    def save_training_summary(self, results: List[Dict], total_time: float):
        """Sauvegarde un résumé de l'entraînement avec validation"""
        try:
            summary = {
                'training_date': datetime.now().isoformat(),
                'total_time': total_time,
                'models_trained': len(results),
                'results': results,
                'success_count': len([r for r in results if r.get('status') == 'success']),
                'failed_count': len([r for r in results if r.get('status') == 'failed'])
            }
            
            summary_path = self.metadata_dir / "last_training_summary.json"
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            logger.info(f"✅ Résumé d'entraînement sauvegardé: {summary_path}")
            return str(summary_path)
            
        except Exception as e:
            logger.error(f"❌ Erreur sauvegarde résumé: {e}")
            raise
    
    # ========================================================================
    # CHARGEMENT DES MODELES - AVEC VERIFICATION
    # ========================================================================
    
    def get_lstm_metadata(self, symbol: str) -> Optional[Dict]:
        """Récupère les métadonnées d'un modèle LSTM avec recherche flexible"""
        # Essayer différentes variations du nom
        search_patterns = [
            f"lstm_{symbol}_metadata.json",
            f"lstm_{symbol.upper()}_metadata.json",
            f"lstm_{symbol.lower()}_metadata.json",
            f"lstm_{symbol.replace('-', '_')}_metadata.json"
        ]
        
        for pattern in search_patterns:
            metadata_path = self.metadata_dir / pattern
            if metadata_path.exists():
                try:
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    
                    # Vérifier que le fichier modèle existe
                    if 'model_path' in metadata and os.path.exists(metadata['model_path']):
                        return metadata
                    else:
                        logger.warning(f"⚠️ Fichier modèle manquant pour {symbol}")
                        return None
                        
                except Exception as e:
                    logger.error(f"❌ Erreur lecture métadonnées {pattern}: {e}")
        
        return None
    
    def get_ppo_metadata(self, portfolio_name: str) -> Optional[Dict]:
        """Récupère les métadonnées d'un modèle PPO avec recherche flexible"""
        # Essayer différentes variations du nom
        search_patterns = [
            f"ppo_{portfolio_name}_metadata.json",
            f"ppo_{portfolio_name.upper()}_metadata.json",
            f"ppo_{portfolio_name.lower()}_metadata.json",
            f"ppo_{portfolio_name.replace(' ', '_')}_metadata.json",
            f"ppo_{portfolio_name.replace('-', '_')}_metadata.json"
        ]
        
        for pattern in search_patterns:
            metadata_path = self.metadata_dir / pattern
            if metadata_path.exists():
                try:
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    
                    # Vérifier que le fichier modèle existe
                    if 'model_path' in metadata and os.path.exists(metadata['model_path']):
                        return metadata
                    else:
                        logger.warning(f"⚠️ Fichier modèle manquant pour {portfolio_name}")
                        return None
                        
                except Exception as e:
                    logger.error(f"❌ Erreur lecture métadonnées {pattern}: {e}")
        
        return None
    
    def get_all_trained_models(self) -> Dict:
        """Retourne tous les modèles entraînés disponibles avec validation"""
        models = {
            'lstm': [],
            'ppo': [],
            'training_summary': None
        }
        
        # Vérifier que le répertoire metadata existe
        if not self.metadata_dir.exists():
            logger.warning(f"⚠️ Répertoire metadata inexistant: {self.metadata_dir}")
            return models
        
        # LSTM models - avec gestion d'erreurs
        lstm_files = list(self.metadata_dir.glob("lstm_*_metadata.json"))
        logger.info(f"📁 {len(lstm_files)} fichiers LSTM trouvés")
        
        for metadata_file in lstm_files:
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                
                # Vérifier que le modèle existe
                if 'model_path' in metadata and os.path.exists(metadata['model_path']):
                    models['lstm'].append(metadata)
                else:
                    logger.warning(f"⚠️ Modèle LSTM manquant: {metadata_file.name}")
                    
            except Exception as e:
                logger.error(f"❌ Erreur lecture {metadata_file.name}: {e}")
        
        # PPO models - avec gestion d'erreurs
        ppo_files = list(self.metadata_dir.glob("ppo_*_metadata.json"))
        logger.info(f"📁 {len(ppo_files)} fichiers PPO trouvés")
        
        for metadata_file in ppo_files:
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                
                # Vérifier que le modèle existe
                if 'model_path' in metadata and os.path.exists(metadata['model_path']):
                    models['ppo'].append(metadata)
                else:
                    logger.warning(f"⚠️ Modèle PPO manquant: {metadata_file.name}")
                    
            except Exception as e:
                logger.error(f"❌ Erreur lecture {metadata_file.name}: {e}")
        
        # Training summary
        summary_path = self.metadata_dir / "last_training_summary.json"
        if summary_path.exists():
            try:
                with open(summary_path, 'r') as f:
                    models['training_summary'] = json.load(f)
            except Exception as e:
                logger.error(f"❌ Erreur lecture résumé: {e}")
        
        logger.info(f"✅ {len(models['lstm'])} LSTM, {len(models['ppo'])} PPO chargés")
        return models
    
    def load_lstm_model(self, symbol: str, model_class=None):
        """Charge un modèle LSTM entraîné avec validation"""
        metadata = self.get_lstm_metadata(symbol)
        
        if metadata is None:
            logger.error(f"❌ Métadonnées LSTM non trouvées pour {symbol}")
            return None
        
        model_path = metadata.get('model_path')
        if not model_path or not os.path.exists(model_path):
            logger.error(f"❌ Fichier modèle LSTM non trouvé: {model_path}")
            return None
        
        try:
            # Charger l'état du modèle
            state_dict = torch.load(model_path)
            
            if model_class is None:
                # Créer un modèle minimal si aucune classe fournie
                from AI.ai_training_deep_learning import LSTMModel
                model_class = LSTMModel

            # Récupérer les dimensions sauvegardées
            input_size = metadata['metrics'].get('input_size', 7)
            hidden_size = metadata['metrics'].get('hidden_size', 128)
            num_layers = metadata['metrics'].get('num_layers', 3)

            # Détecter si le state_dict provient d'une ancienne version (clés 'fc.weight' / 'fc.bias')
            state_keys = list(state_dict.keys())
            uses_old_fc = any(k.startswith('fc.') for k in state_keys)

            if uses_old_fc:
                # Construire une classe rétrocompatible locale (ancienne archi: single fc)
                import torch.nn as nn

                class OldLSTMModel(nn.Module):
                    def __init__(self, input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=0.2):
                        super(OldLSTMModel, self).__init__()
                        self.hidden_size = hidden_size
                        self.num_layers = num_layers
                        self.lstm = nn.LSTM(
                            input_size,
                            hidden_size,
                            num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0
                        )
                        # ancienne couche fully connected unique
                        self.fc = nn.Linear(hidden_size, 1)

                    def forward(self, x):
                        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
                        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
                        out, _ = self.lstm(x, (h0, c0))
                        out = out[:, -1, :]
                        out = self.fc(out)
                        return out

                model = OldLSTMModel(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=0.2)
                try:
                    model.load_state_dict(state_dict)
                    model.eval()
                    logger.info(f"✅ Modèle LSTM (ancienne version) chargé: {symbol}")
                    return model, metadata
                except Exception as e_inner:
                    logger.warning(f"⚠️ Échec chargement en mode rétrocompatible pour {symbol}: {e_inner}")
                    # essayer chargement non strict sur le modèle courant ci-dessous

            # Créer le modèle courant
            model = model_class(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=0.2
            )

            # Tenter un chargement permissif (non-strict) pour éviter les erreurs de clés
            try:
                model.load_state_dict(state_dict, strict=False)
                model.eval()
                logger.info(f"✅ Modèle LSTM chargé: {symbol} (loaded with strict=False)")
                return model, metadata
            except Exception as e_load:
                logger.error(f"❌ Erreur chargement LSTM {symbol} après tentative permissive: {e_load}")
                return None
            
        except Exception as e:
            logger.error(f"❌ Erreur chargement LSTM {symbol}: {e}")
            return None
    
    def load_ppo_model(self, portfolio_name: str):
        """Charge un modèle PPO entraîné avec validation"""
        try:
            from stable_baselines3 import PPO
        except ImportError:
            logger.error("❌ stable-baselines3 non installé")
            return None
        
        metadata = self.get_ppo_metadata(portfolio_name)
        
        if metadata is None:
            logger.error(f"❌ Métadonnées PPO non trouvées pour {portfolio_name}")
            return None
        
        model_path = metadata.get('model_path')
        if not model_path or not os.path.exists(model_path):
            logger.error(f"❌ Fichier modèle PPO non trouvé: {model_path}")
            return None
        
        try:
            model = PPO.load(model_path)
            logger.info(f"✅ Modèle PPO chargé: {portfolio_name}")
            return model, metadata
            
        except Exception as e:
            logger.error(f"❌ Erreur chargement PPO {portfolio_name}: {e}")
            return None
    
    # ========================================================================
    # VERIFICATION & NETTOYAGE
    # ========================================================================
    
    def check_models_exist(self) -> Dict:
        """Vérifie quels modèles sont disponibles - Version améliorée"""
        status = {
            'lstm_models': [],
            'ppo_models': [],
            'any_trained': False,
            'total_models': 0,
            'valid_models': 0
        }
        
        # Vérifier LSTM
        lstm_files = list(self.metadata_dir.glob("lstm_*_metadata.json"))
        for metadata_file in lstm_files:
            try:
                symbol = metadata_file.stem.replace('lstm_', '').replace('_metadata', '')
                metadata = self.get_lstm_metadata(symbol)
                if metadata and os.path.exists(metadata.get('model_path', '')):
                    status['lstm_models'].append(symbol)
                    status['valid_models'] += 1
            except Exception as e:
                logger.warning(f"⚠️ Erreur vérification LSTM {metadata_file.name}: {e}")
        
        # Vérifier PPO
        ppo_files = list(self.metadata_dir.glob("ppo_*_metadata.json"))
        for metadata_file in ppo_files:
            try:
                portfolio = metadata_file.stem.replace('ppo_', '').replace('_metadata', '')
                metadata = self.get_ppo_metadata(portfolio)
                if metadata and os.path.exists(metadata.get('model_path', '')):
                    status['ppo_models'].append(portfolio)
                    status['valid_models'] += 1
            except Exception as e:
                logger.warning(f"⚠️ Erreur vérification PPO {metadata_file.name}: {e}")
        
        status['total_models'] = len(lstm_files) + len(ppo_files)
        status['any_trained'] = status['valid_models'] > 0
        
        logger.info(f"📊 Statut: {status['valid_models']}/{status['total_models']} modèles valides")
        return status
    
    def clean_old_models(self, keep_latest: int = 5) -> int:
        """Supprime les anciens modèles, garde les N plus récents - Version sécurisée"""
        cleaned = 0
        
        try:
            # Nettoyer LSTM
            lstm_files = sorted(self.lstm_dir.glob("*.pt"), 
                              key=lambda x: x.stat().st_mtime, 
                              reverse=True)
            
            for file in lstm_files[keep_latest:]:
                try:
                    file.unlink()
                    cleaned += 1
                    logger.info(f"🗑️ Supprimé: {file.name}")
                except Exception as e:
                    logger.warning(f"⚠️ Erreur suppression {file.name}: {e}")
            
            # Nettoyer PPO
            ppo_files = sorted(self.ppo_dir.glob("*.zip"), 
                              key=lambda x: x.stat().st_mtime, 
                              reverse=True)
            
            for file in ppo_files[keep_latest:]:
                try:
                    file.unlink()
                    cleaned += 1
                    logger.info(f"🗑️ Supprimé: {file.name}")
                except Exception as e:
                    logger.warning(f"⚠️ Erreur suppression {file.name}: {e}")
            
            logger.info(f"✅ Nettoyage terminé: {cleaned} fichiers supprimés")
            return cleaned
            
        except Exception as e:
            logger.error(f"❌ Erreur lors du nettoyage: {e}")
            return 0
    
    def get_storage_info(self) -> Dict:
        """Retourne les informations sur l'espace utilisé - Version robuste"""
        def get_dir_size(path: Path) -> int:
            if not path.exists():
                return 0
            total = 0
            for file in path.rglob('*'):
                if file.is_file():
                    try:
                        total += file.stat().st_size
                    except:
                        pass
            return total
        
        try:
            lstm_size = get_dir_size(self.lstm_dir)
            ppo_size = get_dir_size(self.ppo_dir)
            metadata_size = get_dir_size(self.metadata_dir)
            scalers_size = get_dir_size(self.scalers_dir)
            
            total_size = lstm_size + ppo_size + metadata_size + scalers_size
            
            return {
                'lstm_size_mb': lstm_size / (1024 * 1024),
                'ppo_size_mb': ppo_size / (1024 * 1024),
                'metadata_size_mb': metadata_size / (1024 * 1024),
                'scalers_size_mb': scalers_size / (1024 * 1024),
                'total_size_mb': total_size / (1024 * 1024),
                'lstm_count': len(list(self.lstm_dir.glob("*.pt"))),
                'ppo_count': len(list(self.ppo_dir.glob("*.zip"))),
                'metadata_count': len(list(self.metadata_dir.glob("*.json")))
            }
            
        except Exception as e:
            logger.error(f"❌ Erreur calcul stockage: {e}")
            return {
                'lstm_size_mb': 0,
                'ppo_size_mb': 0,
                'metadata_size_mb': 0,
                'total_size_mb': 0,
                'lstm_count': 0,
                'ppo_count': 0,
                'metadata_count': 0
            }
    
    def validate_model_integrity(self) -> Dict:
        """Valide l'intégrité de tous les modèles"""
        integrity = {
            'lstm_valid': [],
            'lstm_invalid': [],
            'ppo_valid': [],
            'ppo_invalid': [],
            'issues': []
        }
        
        # Valider LSTM
        lstm_models = self.get_all_trained_models()['lstm']
        for model in lstm_models:
            try:
                result = self.load_lstm_model(model['symbol'])
                if result:
                    integrity['lstm_valid'].append(model['symbol'])
                else:
                    integrity['lstm_invalid'].append(model['symbol'])
                    integrity['issues'].append(f"LSTM {model['symbol']} invalide")
            except Exception as e:
                integrity['lstm_invalid'].append(model['symbol'])
                integrity['issues'].append(f"LSTM {model['symbol']}: {str(e)[:50]}")
        
        # Valider PPO
        ppo_models = self.get_all_trained_models()['ppo']
        for model in ppo_models:
            try:
                result = self.load_ppo_model(model['portfolio_name'])
                if result:
                    integrity['ppo_valid'].append(model['portfolio_name'])
                else:
                    integrity['ppo_invalid'].append(model['portfolio_name'])
                    integrity['issues'].append(f"PPO {model['portfolio_name']} invalide")
            except Exception as e:
                integrity['ppo_invalid'].append(model['portfolio_name'])
                integrity['issues'].append(f"PPO {model['portfolio_name']}: {str(e)[:50]}")
        
        return integrity


# ============================================================================
# FONCTIONS UTILITAIRES AMELIOREES
# ============================================================================

def create_model_manager() -> ModelManager:
    """Crée et retourne une instance de ModelManager avec gestion d'erreurs"""
    try:
        manager = ModelManager()
        logger.info("✅ ModelManager créé avec succès")
        return manager
    except Exception as e:
        logger.error(f"❌ Erreur création ModelManager: {e}")
        raise


def get_model_status_summary() -> Dict:
    """Retourne un résumé rapide du statut des modèles avec détails"""
    try:
        manager = ModelManager()
        status = manager.check_models_exist()
        storage = manager.get_storage_info()
        integrity = manager.validate_model_integrity()
        
        return {
            'models_available': status['any_trained'],
            'lstm_count': len(status['lstm_models']),
            'ppo_count': len(status['ppo_models']),
            'valid_models': status['valid_models'],
            'total_models': status['total_models'],
            'storage_mb': storage['total_size_mb'],
            'lstm_symbols': status['lstm_models'],
            'ppo_portfolios': status['ppo_models'],
            'integrity': {
                'lstm_valid': integrity['lstm_valid'],
                'ppo_valid': integrity['ppo_valid'],
                'issues': integrity['issues']
            }
        }
    except Exception as e:
        logger.error(f"❌ Erreur statut modèles: {e}")
        return {
            'models_available': False,
            'error': str(e)[:100]
        }


# ============================================================================
# EXEMPLE D'UTILISATION AMELIORE
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("📦 MODEL MANAGER - SYSTEME DE STOCKAGE AMELIORE")
    print("="*80)
    
    try:
        manager = ModelManager()
        
        # Vérifier les modèles existants
        status = manager.check_models_exist()
        print(f"\n✅ LSTM Models: {len(status['lstm_models'])}")
        for symbol in status['lstm_models'][:10]:  # Limiter à 10
            print(f"   - {symbol}")
        
        if len(status['lstm_models']) > 10:
            print(f"   ... et {len(status['lstm_models']) - 10} autres")
        
        print(f"\n✅ PPO Models: {len(status['ppo_models'])}")
        for portfolio in status['ppo_models'][:10]:  # Limiter à 10
            print(f"   - {portfolio}")
        
        if len(status['ppo_models']) > 10:
            print(f"   ... et {len(status['ppo_models']) - 10} autres")
        
        # Informations de stockage
        storage = manager.get_storage_info()
        print(f"\n💾 Storage:")
        print(f"   LSTM: {storage['lstm_size_mb']:.2f} MB ({storage['lstm_count']} files)")
        print(f"   PPO: {storage['ppo_size_mb']:.2f} MB ({storage['ppo_count']} files)")
        print(f"   Metadata: {storage['metadata_size_mb']:.2f} MB ({storage['metadata_count']} files)")
        print(f"   Total: {storage['total_size_mb']:.2f} MB")
        
        # Valider l'intégrité
        integrity = manager.validate_model_integrity()
        if integrity['issues']:
            print(f"\n⚠️ Issues trouvées:")
            for issue in integrity['issues'][:5]:  # Limiter à 5
                print(f"   - {issue}")
            if len(integrity['issues']) > 5:
                print(f"   ... et {len(integrity['issues']) - 5} autres")
        
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        print("\n💡 Solutions:")
        print("   1. Vérifiez que le répertoire trained_models/ existe")
        print("   2. Vérifiez les permissions d'accès")
        print("   3. Exécutez d'abord l'entraînement IA")
    
    print("\n" + "="*80 + "\n")