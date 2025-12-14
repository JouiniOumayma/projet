# portfolio_page.py
# ============================================================================
# PAGE PORTFOLIO
# ============================================================================

import streamlit as st
from typing import Optional


class PortfolioPage:
    """Page d'affichage du portfolio"""
    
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
    
    def _render_portfolio_details(self, model: dict):
        """Affiche les details d'un portfolio"""
        metrics = model['metrics']
        
        # Verifier si les metriques sont completes (ancien format vs nouveau format)
        has_complete_metrics = all(key in metrics for key in [
            'train_roi', 'test_roi', 'train_sharpe', 'test_sharpe',
            'test_win_rate', 'test_max_drawdown'
        ])
        
        if not has_complete_metrics:
            st.warning(
                f"⚠️ **Portfolio avec metriques incompletes**\n\n"
                f"Ce portfolio a ete entraine avec une ancienne version du code qui ne sauvegardait pas toutes les metriques. "
                f"Pour afficher les metriques completes, veuillez re-entrainer ce portfolio avec la commande :\n\n"
                f"```bash\npython AI/ai_training_deep_learning.py --mode demo --days 90\n```"
            )
            st.divider()
            
            # Afficher les metriques disponibles (ancien format)
            if 'roi' in metrics:
                st.info(f"**ROI disponible (ancien format):** {metrics.get('roi', 0)*100:.2f}%")
            if 'final_value' in metrics:
                st.info(f"**Valeur finale disponible (ancien format):** ${metrics.get('final_value', 0):.2f}")
            return
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            test_roi = metrics.get('test_roi', 0)
            if abs(test_roi) < 0.01:
                st.metric("ROI Test", f"{test_roi*100:.4f}%")
            else:
                st.metric("ROI Test", f"{test_roi*100:.2f}%")
        
        with col2:
            test_sharpe = metrics.get('test_sharpe', 0)
            if abs(test_sharpe) < 0.01:
                st.metric("Sharpe Ratio", f"{test_sharpe:.6f}")
            else:
                st.metric("Sharpe Ratio", f"{test_sharpe:.3f}")
        
        with col3:
            test_win_rate = metrics.get('test_win_rate', 0)
            st.metric("Win Rate", f"{test_win_rate:.1f}%")
        
        with col4:
            test_drawdown = metrics.get('test_max_drawdown', 0)
            if abs(test_drawdown) < 0.01:
                st.metric("Max Drawdown", f"{test_drawdown:.4f}%")
            else:
                st.metric("Max Drawdown", f"{test_drawdown:.2f}%")
    
    def render(self):
        """Affiche la page"""
        st.markdown(
            '<h2 class="section-header">Optimisation de Portefeuille</h2>',
            unsafe_allow_html=True
        )
        
        st.info(
            "Cette section affiche les resultats d'optimisation de portefeuille "
            "generees par les modeles PPO."
        )
        
        if not self.model_manager:
            st.error("ModelManager non disponible.")
            return
        
        all_models = self.model_manager.get_all_trained_models()
        
        if all_models['ppo']:
            # Separer les portfolios avec metriques completes et incompletes
            complete_portfolios = []
            incomplete_portfolios = []
            
            for model in all_models['ppo']:
                metrics = model.get('metrics', {})
                has_complete_metrics = all(key in metrics for key in [
                    'train_roi', 'test_roi', 'train_sharpe', 'test_sharpe',
                    'test_win_rate', 'test_max_drawdown'
                ])
                
                if has_complete_metrics:
                    complete_portfolios.append(model)
                else:
                    incomplete_portfolios.append(model)
            
            # Afficher d'abord les portfolios complets
            for model in complete_portfolios:
                st.subheader(f"Portfolio: {model['portfolio_name']}")
                self._render_portfolio_details(model)
                st.markdown("---")
            
            # Afficher ensuite les portfolios incomplets avec un avertissement
            if incomplete_portfolios:
                st.divider()
                st.markdown("### ⚠️ Portfolios avec Metriques Incompletes")
                st.info(
                    "Les portfolios suivants ont ete entraines avec une ancienne version et necessitent un re-entrainement "
                    "pour afficher toutes les metriques."
                )
                
                for model in incomplete_portfolios:
                    st.subheader(f"Portfolio: {model['portfolio_name']} - ⚠️ Metriques incompletes")
                    self._render_portfolio_details(model)
                    st.markdown("---")
        else:
            st.warning(
                "Aucun modele PPO disponible. Entrainez d'abord un modele PPO."
            )

