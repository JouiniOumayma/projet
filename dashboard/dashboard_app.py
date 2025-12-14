# dashboard_app.py - VERSION CORRIGEE
# ============================================================================
# APPLICATION DASHBOARD PRINCIPALE - AVEC GESTION D'ERREURS
# ============================================================================

import streamlit as st
import sys
import os
import traceback
from typing import Optional

# Ajouter le chemin courant pour les imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configuration de la page
st.set_page_config(
    page_title="Trading AI Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .section-header {
        color: #2E86AB;
        border-bottom: 2px solid #2E86AB;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #2E86AB;
        margin-bottom: 10px;
    }
    .stButton button {
        width: 100%;
        background-color: #2E86AB;
        color: white;
    }
    .stButton button:hover {
        background-color: #1a5276;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


class TradingDashboardApp:
    """Application dashboard principale avec gestion d'erreurs"""
    
    def __init__(self):
        self.pages = {}
        self.current_page = None
        self._init_pages()
    
    def _init_pages(self):
        """Initialise les pages avec gestion d'erreurs"""
        try:
            # Dashboard
            from dashboard.dashboard_page import DashboardPage
            self.pages["dashboard"] = {
                "name": "📊 Dashboard",
                "icon": "📊",
                "module": DashboardPage
            }
            
            # Modèles AI
            from dashboard.models_page import ModelsPage
            self.pages["models"] = {
                "name": "🤖 Modèles AI",
                "icon": "🤖",
                "module": ModelsPage
            }
            
            # Portfolio
            from dashboard.portfolio_page import PortfolioPage
            self.pages["portfolio"] = {
                "name": "📈 Portfolio",
                "icon": "📈",
                "module": PortfolioPage
            }
            
            # Données
            from dashboard.data_page import DataPage
            self.pages["data"] = {
                "name": "💾 Données",
                "icon": "💾",
                "module": DataPage
            }
            
            # Indicateurs
            from dashboard.indicators_page import IndicatorsPage
            self.pages["indicators"] = {
                "name": "📊 Indicateurs",
                "icon": "📊",
                "module": IndicatorsPage
            }
            
            st.success(f"✅ {len(self.pages)} pages chargées avec succès")
            
        except ImportError as e:
            st.error(f"❌ Erreur d'importation: {str(e)[:100]}")
            st.code(traceback.format_exc())
            
            # Pages minimales en cas d'erreur
            self._create_fallback_pages()
    
    def _create_fallback_pages(self):
        """Crée des pages minimales en cas d'erreur"""
        class FallbackPage:
            def __init__(self, name):
                self.name = name
            
            def render(self):
                st.error(f"Page {self.name} non disponible")
                st.info("Vérifiez les imports dans dashboard_app.py")
        
        self.pages = {
            "dashboard": {"name": "Dashboard", "module": lambda: FallbackPage("Dashboard")},
            "models": {"name": "Modèles", "module": lambda: FallbackPage("Modèles")},
            "portfolio": {"name": "Portfolio", "module": lambda: FallbackPage("Portfolio")},
            "data": {"name": "Données", "module": lambda: FallbackPage("Données")},
            "indicators": {"name": "Indicateurs", "module": lambda: FallbackPage("Indicateurs")}
        }
    
    def render_sidebar(self):
        """Affiche la sidebar avec navigation"""
        with st.sidebar:
            st.title("📈 Trading AI")
            st.markdown("---")
            
            # Navigation
            st.subheader("Navigation")
            page_options = [page["name"] for page in self.pages.values()]
            selected_page_name = st.selectbox(
                "Sélectionnez une page",
                page_options,
                label_visibility="collapsed"
            )
            
            # Trouver la clé de la page sélectionnée
            for key, page in self.pages.items():
                if page["name"] == selected_page_name:
                    self.current_page = key
                    break
            
            st.markdown("---")
            
            # Statut du système
            self.render_system_status()
            
            st.markdown("---")
            
            # Actions rapides
            st.subheader("⚡ Actions Rapides")
            if st.button("🔄 Rafraîchir", use_container_width=True):
                st.rerun()
            
            if st.button("🐛 Mode Debug", use_container_width=True):
                st.session_state.debug_mode = not st.session_state.get('debug_mode', False)
                st.rerun()
    
    def render_system_status(self):
        """Affiche le statut du système"""
        st.subheader("📊 Statut")
        
        try:
            from AI.model_manager import get_model_status_summary
            status = get_model_status_summary()
            
            # Métriques
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Modèles LSTM", status.get('lstm_count', 0))
            with col2:
                st.metric("Modèles PPO", status.get('ppo_count', 0))
            
            # Statut global
            if status.get('models_available'):
                st.success("✅ Système opérationnel")
            else:
                st.warning("⚠️ Entraînez des modèles")
                
        except Exception as e:
            st.warning(f"⚠️ Statut: {str(e)[:50]}")
    
    def render_page(self):
        """Affiche la page sélectionnée avec gestion d'erreurs"""
        if self.current_page not in self.pages:
            st.error("Page non trouvée")
            return
        
        page_info = self.pages[self.current_page]
        st.title(f"{page_info['icon']} {page_info['name']}")
        
        try:
            # Créer l'instance de la page
            if callable(page_info["module"]):
                page_instance = page_info["module"]()
            else:
                page_instance = page_info["module"]()
            
            # Mode debug
            debug_mode = st.session_state.get('debug_mode', False)
            
            if debug_mode:
                with st.expander("🔧 Mode Debug", expanded=True):
                    st.write("**Page info:**", page_info)
                    st.write("**Instance:**", page_instance)
            
            # Rendre la page avec gestion d'erreurs
            try:
                page_instance.render()
                
            except Exception as e:
                st.error(f"❌ Erreur lors du rendu de la page: {str(e)[:200]}")
                
                if debug_mode:
                    with st.expander("🔍 Détails de l'erreur"):
                        st.code(traceback.format_exc())
                
                # Suggestions
                st.markdown("""
                **💡 Suggestions de résolution:**
                1. Vérifiez que les modèles sont correctement entraînés
                2. Exécutez le diagnostic: `python check_system.py`
                3. Vérifiez les logs dans la console
                """)
                
        except Exception as e:
            st.error(f"❌ Erreur création instance: {str(e)[:200]}")
            st.code(traceback.format_exc())
    
    def run(self):
        """Exécute l'application dashboard"""
        try:
            # Initialiser session state
            if 'debug_mode' not in st.session_state:
                st.session_state.debug_mode = False
            
            # Afficher la sidebar
            self.render_sidebar()
            
            # Afficher la page
            self.render_page()
            
            # Footer
            st.markdown("---")
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.caption("Trading AI Dashboard v1.0")
            with col2:
                if st.session_state.get('debug_mode', False):
                    st.success("🐛 Mode Debug Activé")
            with col3:
                st.caption(f"Page: {self.current_page}")
                
        except Exception as e:
            st.error(f"❌ Erreur critique dans l'application: {str(e)}")
            st.code(traceback.format_exc())


# Point d'entrée
if __name__ == "__main__":
    try:
        app = TradingDashboardApp()
        app.run()
    except Exception as e:
        st.error(f"❌ Application crash: {str(e)}")
        st.code(traceback.format_exc())