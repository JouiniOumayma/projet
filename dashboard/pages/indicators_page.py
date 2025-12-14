# indicators_page.py
# ============================================================================
# PAGE INDICATEURS
# ============================================================================

import streamlit as st


class IndicatorsPage:
    """Page d'affichage des indicateurs techniques"""
    
    def render(self):
        """Affiche la page"""
        st.markdown(
            '<h2 class="section-header">Indicateurs Techniques</h2>',
            unsafe_allow_html=True
        )
        
        st.info(
            "Cette section affiche les indicateurs techniques calcules "
            "sur les donnees de marche."
        )
        
        st.subheader("Indicateurs Calcules")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("RSI", "45.2")
            st.metric("MACD", "0.0234")
        
        with col2:
            st.metric("Bollinger Position", "0.65")
            st.metric("Volume Ratio", "1.23")
        
        with col3:
            st.metric("Momentum", "+2.5%")
            st.metric("Volatility", "0.0156")
        
        st.info("Pour afficher les indicateurs reels, executez: python compute_indicators.py")

