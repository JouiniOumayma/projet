# footer.py
# ============================================================================
# COMPOSANT FOOTER
# ============================================================================

import streamlit as st


class FooterComponent:
    """Composant de pied de page"""
    
    def render(self):
        """Affiche le footer"""
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: #7f8c8d; padding: 2rem;'>
            <p><strong>Trading Analytics Platform</strong></p>
            <p>Systeme d'analyse quantitative avec Intelligence Artificielle</p>
            <p>Data Collection | AI Training | Portfolio Optimization | Technical Indicators</p>
        </div>
        """, unsafe_allow_html=True)