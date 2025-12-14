# sidebar.py
# ============================================================================
# COMPOSANT SIDEBAR
# ============================================================================

import streamlit as st


class SidebarComponent:
    """Composant de la barre laterale"""
    
    def __init__(self):
        self.pages = [
            "Dashboard",
            "Modeles AI",
            "Portfolio",
            "Indicateurs",
            "Donnees"
        ]
    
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
    
    def render(self) -> str:
        """Affiche la sidebar et retourne la page selectionnee"""
        with st.sidebar:
            st.title("Navigation")
            selected_page = st.radio(
                "Choisir une section",
                self.pages,
                index=0
            )
            
            st.markdown("---")
            st.title("Statut Systeme")
            
            model_manager = self._get_model_manager()
            if model_manager:
                status = model_manager.check_models_exist()
                st.success(f"LSTM Models: {len(status['lstm_models'])}")
                st.success(f"PPO Models: {len(status['ppo_models'])}")
                
                storage = model_manager.get_storage_info()
                st.info(f"Stockage: {storage['total_size_mb']:.1f} MB")
            else:
                st.warning("ModelManager non disponible")
            
            return selected_page