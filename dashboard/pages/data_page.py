# data_page.py
# ============================================================================
# PAGE DONNEES
# ============================================================================

import streamlit as st
from typing import Optional


class DataPage:
    """Page de gestion des donnees"""
    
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
    
    def _render_data_collection(self):
        """Affiche la section de collecte de donnees"""
        st.subheader("Collecte de Donnees")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Backfill Historique")
            st.info("Charge les donnees historiques depuis yfinance")
            if st.button("Lancer Backfill", use_container_width=True):
                st.info("Executez: python backfill_hybrid.py")
        
        with col2:
            st.markdown("### Stream Temps Reel")
            st.info("Collecte les donnees en temps reel")
            if st.button("Lancer Stream", use_container_width=True):
                st.info("Executez: python stream_realtime_parallel.py")
    
    def _render_training_section(self):
        """Affiche la section d'entrainement"""
        st.subheader("Entrainement des Modeles")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Mode Demo (Rapide)")
            st.info("Entrainement rapide pour test (~2-3 minutes)")
            if st.button("Lancer Training Demo", use_container_width=True):
                st.info(
                    "Executez: python AI/ai_training_deep_learning.py "
                    "--mode demo --days 90"
                )
        
        with col2:
            st.markdown("### Mode Production (Complet)")
            st.info("Entrainement complet (~10-15 minutes)")
            if st.button("Lancer Training Production", use_container_width=True):
                st.info(
                    "Executez: python AI/ai_training_deep_learning.py "
                    "--mode production --days 365"
                )
    
    def _render_models_status(self):
        """Affiche le statut des modeles"""
        if not self.model_manager:
            return
        
        st.subheader("Statut des Modeles")
        status = self.model_manager.check_models_exist()
        
        if status['any_trained']:
            st.success(
                f"Modeles disponibles: "
                f"{len(status['lstm_models']) + len(status['ppo_models'])}"
            )
            st.write(
                f"LSTM: {', '.join(status['lstm_models']) if status['lstm_models'] else 'Aucun'}"
            )
            st.write(
                f"PPO: {', '.join(status['ppo_models']) if status['ppo_models'] else 'Aucun'}"
            )
        else:
            st.warning("Aucun modele entraine. Lancez l'entrainement d'abord.")
    
    def render(self):
        """Affiche la page"""
        st.markdown(
            '<h2 class="section-header">Gestion des Donnees</h2>',
            unsafe_allow_html=True
        )
        
        self._render_data_collection()
        st.markdown("---")
        self._render_training_section()
        st.markdown("---")
        self._render_models_status()

