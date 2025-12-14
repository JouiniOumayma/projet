# header.py
# ============================================================================
# COMPOSANT HEADER
# ============================================================================

import streamlit as st


class HeaderComponent:
    """Composant d'en-tete du dashboard"""
    
    def render(self):
        """Affiche le header"""
        st.markdown(
            '<h1 class="main-header">📊 Trading Analytics Platform</h1>',
            unsafe_allow_html=True
        )
        st.markdown("---")