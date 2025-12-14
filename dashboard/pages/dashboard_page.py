# dashboard_page.py
# ============================================================================
# PAGE DASHBOARD - VUE D'ENSEMBLE
# ============================================================================

import streamlit as st
import pandas as pd
from typing import Optional


class DashboardPage:
    """Page principale du dashboard"""
    
    def __init__(self):
        self.model_manager = self._get_model_manager()
    
    def _get_model_manager(self):
        """Recupere le ModelManager"""
        try:
            from AI.model_manager import ModelManager
            # Verifier si l'attribut existe avant d'y acceder
            if 'model_manager' not in st.session_state or st.session_state.model_manager is None:
                st.session_state.model_manager = ModelManager()
            return st.session_state.model_manager
        except (ImportError, AttributeError):
            return None
    
    def _render_overview_metrics(self):
        """Affiche les metriques d'apercu"""
        if not self.model_manager:
            st.warning("ModelManager non disponible")
            return
        
        status = self.model_manager.check_models_exist()
        storage = self.model_manager.get_storage_info()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Modeles LSTM", len(status['lstm_models']))
        
        with col2:
            st.metric("Modeles PPO", len(status['ppo_models']))
        
        with col3:
            st.metric("Stockage", f"{storage['total_size_mb']:.1f} MB")
        
        with col4:
            all_models = self.model_manager.get_all_trained_models()
            if all_models['training_summary']:
                last_training = all_models['training_summary']['training_date'][:10]
                st.metric("Dernier Training", last_training)
            else:
                st.metric("Dernier Training", "Aucun")
    
    def _render_models_summary(self):
        """Affiche le resume des modeles"""
        if not self.model_manager:
            return
        
        all_models = self.model_manager.get_all_trained_models()
        
        if all_models['lstm']:
            st.subheader("Modeles LSTM")
            lstm_data = []
            for m in all_models['lstm']:
                metrics = m.get('metrics', {})
                # Verifier si les metriques sont completes
                has_complete_metrics = all(key in metrics for key in [
                    'train_mae', 'test_mae', 'train_samples', 'test_samples',
                    'train_direction_accuracy', 'test_direction_accuracy'
                ])
                
                if has_complete_metrics:
                    lstm_data.append({
                        'Symbole': m['symbol'],
                        'Date': m['trained_at'][:10],
                        'MAE Test': f"{metrics.get('test_mae', 0):.6f}",
                        'Accuracy': f"{metrics.get('test_direction_accuracy', 0):.2f}%",
                        'R2 Score': f"{metrics.get('test_r2_score', 0):.4f}"
                    })
                else:
                    # Afficher les modeles incomplets avec un indicateur
                    lstm_data.append({
                        'Symbole': f"{m['symbol']} ⚠️",
                        'Date': m['trained_at'][:10],
                        'MAE Test': "N/A (ancien format)",
                        'Accuracy': "N/A (ancien format)",
                        'R2 Score': "N/A (ancien format)"
                    })
            
            if lstm_data:
                lstm_df = pd.DataFrame(lstm_data)
                st.dataframe(lstm_df, use_container_width=True)
                
                # Afficher un avertissement si des modeles incomplets sont presents
                incomplete_count = sum(1 for m in all_models['lstm'] 
                                     if not all(key in m.get('metrics', {}) for key in [
                                         'train_mae', 'test_mae', 'train_samples', 'test_samples',
                                         'train_direction_accuracy', 'test_direction_accuracy'
                                     ]))
                if incomplete_count > 0:
                    st.warning(
                        f"⚠️ {incomplete_count} modele(s) avec metriques incompletes (ancien format). "
                        f"Re-entrainez ces modeles pour afficher toutes les metriques."
                    )
        
        if all_models['ppo']:
            st.subheader("Modeles PPO")
            ppo_data = []
            incomplete_count = 0
            
            for m in all_models['ppo']:
                metrics = m.get('metrics', {})
                # Verifier si les metriques sont completes
                has_complete_metrics = all(key in metrics for key in [
                    'train_roi', 'test_roi', 'train_sharpe', 'test_sharpe',
                    'test_win_rate', 'test_max_drawdown'
                ])
                
                if has_complete_metrics:
                    test_roi = metrics.get('test_roi', 0)
                    test_sharpe = metrics.get('test_sharpe', 0)
                    roi_str = f"{test_roi*100:.4f}%" if abs(test_roi) < 0.01 else f"{test_roi*100:.2f}%"
                    sharpe_str = f"{test_sharpe:.6f}" if abs(test_sharpe) < 0.01 else f"{test_sharpe:.3f}"
                    
                    ppo_data.append({
                        'Portfolio': m['portfolio_name'],
                        'Date': m['trained_at'][:10],
                        'ROI Test': roi_str,
                        'Sharpe Test': sharpe_str,
                        'Win Rate': f"{metrics.get('test_win_rate', 0):.1f}%"
                    })
                else:
                    # Afficher les portfolios incomplets avec un indicateur
                    incomplete_count += 1
                    ppo_data.append({
                        'Portfolio': f"{m['portfolio_name']} ⚠️",
                        'Date': m['trained_at'][:10],
                        'ROI Test': "N/A (ancien format)",
                        'Sharpe Test': "N/A (ancien format)",
                        'Win Rate': "N/A (ancien format)"
                    })
            
            if ppo_data:
                ppo_df = pd.DataFrame(ppo_data)
                st.dataframe(ppo_df, use_container_width=True)
                
                # Afficher un avertissement si des portfolios incomplets sont presents
                if incomplete_count > 0:
                    st.warning(
                        f"⚠️ {incomplete_count} portfolio(s) avec metriques incompletes (ancien format). "
                        f"Re-entrainez ces portfolios pour afficher toutes les metriques."
                    )
    
    def render(self):
        """Affiche la page"""
        st.markdown('<h2 class="section-header">Vue d\'ensemble</h2>', unsafe_allow_html=True)
        
        self._render_overview_metrics()
        st.markdown("---")
        self._render_models_summary()

