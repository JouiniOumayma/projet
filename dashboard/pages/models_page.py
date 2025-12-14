# models_page.py
# ============================================================================
# PAGE MODELES AI
# ============================================================================

import streamlit as st
import plotly.graph_objects as go
from typing import Optional


class ModelsPage:
    """Page d'affichage des modeles AI"""
    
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
    
    def _render_lstm_models(self, models: list):
        """Affiche les modeles LSTM"""
        st.subheader("Modeles LSTM - Prediction de Rendements")
        
        if not models:
            st.warning("Aucun modele LSTM entraine. Lancez l'entrainement d'abord.")
            return
        
        # Separer les modeles avec metriques completes et incompletes
        complete_models = []
        incomplete_models = []
        
        for model in models:
            metrics = model.get('metrics', {})
            has_complete_metrics = all(key in metrics for key in [
                'train_mae', 'test_mae', 'train_samples', 'test_samples',
                'train_direction_accuracy', 'test_direction_accuracy'
            ])
            
            if has_complete_metrics:
                complete_models.append(model)
            else:
                incomplete_models.append(model)
        
        # Afficher d'abord les modeles complets
        for model in complete_models:
            with st.expander(
                f"Model LSTM - {model['symbol']} (Entraine le {model['trained_at'][:10]})",
                expanded=False
            ):
                self._render_lstm_details(model)
        
        # Afficher ensuite les modeles incomplets avec un avertissement
        if incomplete_models:
            st.divider()
            st.markdown("### ⚠️ Modeles avec Metriques Incompletes")
            st.info(
                "Les modeles suivants ont ete entraines avec une ancienne version et necessitent un re-entrainement "
                "pour afficher toutes les metriques."
            )
            
            for model in incomplete_models:
                with st.expander(
                    f"Model LSTM - {model['symbol']} (Entraine le {model['trained_at'][:10]}) - ⚠️ Metriques incompletes",
                    expanded=False
                ):
                    self._render_lstm_details(model)
    
    def _render_lstm_details(self, model: dict):
        """Affiche les details d'un modele LSTM"""
        metrics = model['metrics']
        
        # Verifier si les metriques sont completes (ancien format vs nouveau format)
        has_complete_metrics = all(key in metrics for key in [
            'train_mae', 'test_mae', 'train_samples', 'test_samples',
            'train_direction_accuracy', 'test_direction_accuracy'
        ])
        
        if not has_complete_metrics:
            st.warning(
                f"⚠️ **Modele avec metriques incompletes**\n\n"
                f"Ce modele a ete entraine avec une ancienne version du code qui ne sauvegardait pas toutes les metriques. "
                f"Pour afficher les metriques completes, veuillez re-entrainer ce modele avec la commande :\n\n"
                f"```bash\npython AI/ai_training_deep_learning.py --mode demo --days 90\n```"
            )
            st.divider()
            
            # Afficher les metriques disponibles (ancien format)
            if 'mae' in metrics:
                st.info(f"**MAE disponible (ancien format):** {metrics.get('mae', 0):.6f}")
            return
        
        # En-tete avec informations generales
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.metric("Echantillons Train", f"{metrics.get('train_samples', 0):,}")
        with col_info2:
            st.metric("Echantillons Test", f"{metrics.get('test_samples', 0):,}")
        with col_info3:
            st.metric("Split Train/Test", "80% / 20%")
        
        st.divider()
        
        # Metriques d'entrainement et test cote a cote
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Metriques d'Entrainement (80%)")
            st.markdown("---")
            
            # MAE
            train_mae = metrics.get('train_mae', 0)
            st.metric("MAE (Mean Absolute Error)", f"{train_mae:.6f}")
            
            # RMSE
            train_rmse = metrics.get('train_rmse', 0)
            st.metric("RMSE (Root Mean Squared Error)", f"{train_rmse:.6f}")
            
            # R2 Score
            train_r2 = metrics.get('train_r2_score', 0)
            st.metric("R² Score", f"{train_r2:.4f}")
            
            # Direction Accuracy (ACCURACY)
            train_acc = metrics.get('train_direction_accuracy', 0)
            st.metric(
                "Accuracy (Direction)", 
                f"{train_acc:.2f}%",
                help="Pourcentage de predictions correctes de la direction (haut/bas)"
            )
            
            # MSE
            train_mse = metrics.get('train_mse', 0)
            with st.expander("Autres metriques"):
                st.metric("MSE (Mean Squared Error)", f"{train_mse:.6f}")
                st.metric("Epochs", f"{metrics.get('epochs', 0)}")
                st.metric("Temps d'entrainement", f"{metrics.get('training_time', 0):.2f}s")
        
        with col2:
            st.markdown("### Metriques de Test (20%)")
            st.markdown("---")
            
            # MAE
            test_mae = metrics.get('test_mae', 0)
            st.metric("MAE (Mean Absolute Error)", f"{test_mae:.6f}")
            
            # RMSE
            test_rmse = metrics.get('test_rmse', 0)
            st.metric("RMSE (Root Mean Squared Error)", f"{test_rmse:.6f}")
            
            # R2 Score
            test_r2 = metrics.get('test_r2_score', 0)
            st.metric("R² Score", f"{test_r2:.4f}")
            
            # Direction Accuracy (ACCURACY) - La plus importante
            test_acc = metrics.get('test_direction_accuracy', 0)
            st.metric(
                "Accuracy (Direction)", 
                f"{test_acc:.2f}%",
                help="Pourcentage de predictions correctes de la direction (haut/bas) - METRIQUE PRINCIPALE"
            )
            
            # MSE
            test_mse = metrics.get('test_mse', 0)
            with st.expander("Autres metriques"):
                st.metric("MSE (Mean Squared Error)", f"{test_mse:.6f}")
        
        st.divider()
        
        # Resume
        test_acc = metrics.get('test_direction_accuracy', 0)
        st.info(
            f"**Resume:** Le modele a ete entraine sur {metrics.get('train_samples', 0):,} echantillons "
            f"et teste sur {metrics.get('test_samples', 0):,} echantillons. "
            f"Accuracy finale (test): **{test_acc:.2f}%**"
        )
    
    def _create_lstm_comparison_chart(self, model: dict) -> go.Figure:
        """Cree un graphique de comparaison train/test pour LSTM"""
        metrics = model['metrics']
        
        # Preparer les donnees
        train_mae = metrics.get('train_mae', 0)
        train_rmse = metrics.get('train_rmse', 0)
        train_r2 = metrics.get('train_r2_score', 0)
        train_acc = metrics.get('train_direction_accuracy', 0) / 100  # Normalise en decimal
        
        test_mae = metrics.get('test_mae', 0)
        test_rmse = metrics.get('test_rmse', 0)
        test_r2 = metrics.get('test_r2_score', 0)
        test_acc = metrics.get('test_direction_accuracy', 0) / 100  # Normalise en decimal
        
        fig = go.Figure()
        
        # Barres pour train
        fig.add_trace(go.Bar(
            x=['MAE', 'RMSE', 'R² Score', 'Accuracy'],
            y=[train_mae, train_rmse, train_r2, train_acc],
            name='Train (80%)',
            marker_color='#3498db',
            text=[
                f'{train_mae:.4f}',
                f'{train_rmse:.4f}',
                f'{train_r2:.3f}',
                f'{train_acc*100:.1f}%'
            ],
            textposition='auto'
        ))
        
        # Barres pour test
        fig.add_trace(go.Bar(
            x=['MAE', 'RMSE', 'R² Score', 'Accuracy'],
            y=[test_mae, test_rmse, test_r2, test_acc],
            name='Test (20%)',
            marker_color='#e74c3c',
            text=[
                f'{test_mae:.4f}',
                f'{test_rmse:.4f}',
                f'{test_r2:.3f}',
                f'{test_acc*100:.1f}%'
            ],
            textposition='auto'
        ))
        
        fig.update_layout(
            title=f"Comparaison Train/Test - {model['symbol']}",
            barmode='group',
            height=400,
            yaxis_title="Valeur",
            xaxis_title="Metrique",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        return fig
    
    def _render_ppo_models(self, models: list):
        """Affiche les modeles PPO"""
        st.subheader("Modeles PPO - Optimisation de Portefeuille")
        
        if not models:
            st.warning("Aucun modele PPO entraine. Lancez l'entrainement d'abord.")
            return
        
        # Separer les modeles avec metriques completes et incompletes
        complete_models = []
        incomplete_models = []
        
        for model in models:
            metrics = model.get('metrics', {})
            has_complete_metrics = all(key in metrics for key in [
                'train_roi', 'test_roi', 'train_sharpe', 'test_sharpe',
                'test_win_rate', 'test_max_drawdown'
            ])
            
            if has_complete_metrics:
                complete_models.append(model)
            else:
                incomplete_models.append(model)
        
        # Afficher d'abord les modeles complets
        for model in complete_models:
            with st.expander(
                f"Model PPO - {model['portfolio_name']} (Entraine le {model['trained_at'][:10]})",
                expanded=False
            ):
                self._render_ppo_details(model)
        
        # Afficher ensuite les modeles incomplets avec un avertissement
        if incomplete_models:
            st.divider()
            st.markdown("### ⚠️ Modeles avec Metriques Incompletes")
            st.info(
                "Les modeles suivants ont ete entraines avec une ancienne version et necessitent un re-entrainement "
                "pour afficher toutes les metriques."
            )
            
            for model in incomplete_models:
                with st.expander(
                    f"Model PPO - {model['portfolio_name']} (Entraine le {model['trained_at'][:10]}) - ⚠️ Metriques incompletes",
                    expanded=False
                ):
                    self._render_ppo_details(model)
    
    def _render_ppo_details(self, model: dict):
        """Affiche les details d'un modele PPO"""
        metrics = model['metrics']
        
        # Verifier si les metriques sont completes (ancien format vs nouveau format)
        has_complete_metrics = all(key in metrics for key in [
            'train_roi', 'test_roi', 'train_sharpe', 'test_sharpe',
            'test_win_rate', 'test_max_drawdown'
        ])
        
        if not has_complete_metrics:
            st.warning(
                f"⚠️ **Modele avec metriques incompletes**\n\n"
                f"Ce modele a ete entraine avec une ancienne version du code qui ne sauvegardait pas toutes les metriques. "
                f"Pour afficher les metriques completes, veuillez re-entrainer ce modele avec la commande :\n\n"
                f"```bash\npython AI/ai_training_deep_learning.py --mode demo --days 90\n```"
            )
            st.divider()
            
            # Afficher les metriques disponibles (ancien format)
            if 'roi' in metrics:
                st.info(f"**ROI disponible (ancien format):** {metrics.get('roi', 0)*100:.2f}%")
            if 'final_value' in metrics:
                st.info(f"**Valeur finale disponible (ancien format):** ${metrics.get('final_value', 0):.2f}")
            return
        
        # En-tete avec informations generales
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.metric("Timesteps", f"{metrics.get('timesteps', 0):,}")
        with col_info2:
            st.metric("Mode", metrics.get('mode', 'demo').upper())
        with col_info3:
            st.metric("Split Train/Test", "80% / 20%")
        
        st.divider()
        
        # Metriques d'entrainement et test cote a cote
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Metriques d'Entrainement (80%)")
            st.markdown("---")
            
            # ROI
            train_roi = metrics.get('train_roi', 0)
            st.metric(
                "ROI (Return on Investment)", 
                f"{train_roi*100:.2f}%",
                help="Rendement obtenu sur l'ensemble d'entrainement"
            )
            
            # Sharpe Ratio
            train_sharpe = metrics.get('train_sharpe', 0)
            st.metric(
                "Sharpe Ratio", 
                f"{train_sharpe:.3f}",
                help="Ratio de Sharpe: rendement ajuste au risque (bon si > 1.0)"
            )
            
            with st.expander("Details d'entrainement"):
                st.metric("Temps d'entrainement", f"{metrics.get('training_time', 0):.2f}s")
                st.metric("Eval Steps", f"{metrics.get('eval_steps', 0):,}")
        
        with col2:
            st.markdown("### Metriques de Test (20%)")
            st.markdown("---")
            
            # ROI
            test_roi = metrics.get('test_roi', 0)
            if abs(test_roi) < 0.01:
                st.metric(
                    "ROI (Return on Investment)", 
                    f"{test_roi*100:.4f}%",
                    help="Rendement obtenu sur l'ensemble de test - METRIQUE PRINCIPALE"
                )
            else:
                st.metric(
                    "ROI (Return on Investment)", 
                    f"{test_roi*100:.2f}%",
                    help="Rendement obtenu sur l'ensemble de test - METRIQUE PRINCIPALE"
                )
            
            # Sharpe Ratio
            test_sharpe = metrics.get('test_sharpe', 0)
            if abs(test_sharpe) < 0.01:
                st.metric(
                    "Sharpe Ratio", 
                    f"{test_sharpe:.6f}",
                    help="Ratio de Sharpe sur test: rendement ajuste au risque"
                )
            else:
                st.metric(
                    "Sharpe Ratio", 
                    f"{test_sharpe:.3f}",
                    help="Ratio de Sharpe sur test: rendement ajuste au risque"
                )
            
            # Win Rate (Accuracy pour PPO)
            test_win_rate = metrics.get('test_win_rate', 0)
            st.metric(
                "Win Rate (Accuracy)", 
                f"{test_win_rate:.1f}%",
                help="Pourcentage de trades gagnants - METRIQUE D'ACCURACY"
            )
            
            # Max Drawdown
            test_drawdown = metrics.get('test_max_drawdown', 0)
            if abs(test_drawdown) < 0.01:
                st.metric(
                    "Max Drawdown", 
                    f"{test_drawdown:.4f}%",
                    help="Perte maximale depuis un pic (plus bas = mieux)"
                )
            else:
                st.metric(
                    "Max Drawdown", 
                    f"{test_drawdown:.2f}%",
                    help="Perte maximale depuis un pic (plus bas = mieux)"
                )
        
        st.divider()
        
        # Resume avec accuracy
        test_roi = metrics.get('test_roi', 0)
        test_sharpe = metrics.get('test_sharpe', 0)
        test_win_rate = metrics.get('test_win_rate', 0)
        roi_str = f"{test_roi*100:.4f}%" if abs(test_roi) < 0.01 else f"{test_roi*100:.2f}%"
        sharpe_str = f"{test_sharpe:.6f}" if abs(test_sharpe) < 0.01 else f"{test_sharpe:.3f}"
        st.info(
            f"**Resume:** Modele entraine avec {metrics.get('timesteps', 0):,} timesteps. "
            f"Performance sur test: ROI = **{roi_str}**, "
            f"Sharpe = **{sharpe_str}**, "
            f"Win Rate (Accuracy) = **{test_win_rate:.1f}%**"
        )
    
    def _create_ppo_comparison_chart(self, model: dict) -> go.Figure:
        """Cree un graphique de comparaison train/test pour PPO"""
        metrics = model['metrics']
        
        fig = go.Figure()
        
        # ROI
        train_roi = metrics.get('train_roi', 0) * 100
        test_roi = metrics.get('test_roi', 0) * 100
        
        # Sharpe Ratio
        train_sharpe = metrics.get('train_sharpe', 0)
        test_sharpe = metrics.get('test_sharpe', 0)
        
        # Win Rate (normalise pour le graphique)
        test_win_rate = metrics.get('test_win_rate', 0)
        
        fig.add_trace(go.Bar(
            x=['ROI (%)', 'Sharpe Ratio', 'Win Rate (%)'],
            y=[train_roi, train_sharpe, 0],  # Win Rate seulement sur test
            name='Train (80%)',
            marker_color='#3498db',
            text=[f'{train_roi:.2f}%', f'{train_sharpe:.3f}', 'N/A'],
            textposition='auto'
        ))
        fig.add_trace(go.Bar(
            x=['ROI (%)', 'Sharpe Ratio', 'Win Rate (%)'],
            y=[test_roi, test_sharpe, test_win_rate],
            name='Test (20%)',
            marker_color='#e74c3c',
            text=[f'{test_roi:.2f}%', f'{test_sharpe:.3f}', f'{test_win_rate:.1f}%'],
            textposition='auto'
        ))
        
        fig.update_layout(
            title=f"Performance Train/Test - {model['portfolio_name']}",
            barmode='group',
            height=400,
            yaxis_title="Valeur",
            xaxis_title="Metrique"
        )
        return fig
    
    def render(self):
        """Affiche la page"""
        st.markdown(
            '<h2 class="section-header">Intelligence Artificielle - Modeles Entraines</h2>',
            unsafe_allow_html=True
        )
        
        if not self.model_manager:
            st.error("ModelManager non disponible. Impossible d'afficher les modeles.")
            return
        
        all_models = self.model_manager.get_all_trained_models()
        
        tab1, tab2 = st.tabs(["Modeles LSTM", "Modeles PPO"])
        
        with tab1:
            self._render_lstm_models(all_models['lstm'])
        
        with tab2:
            self._render_ppo_models(all_models['ppo'])

