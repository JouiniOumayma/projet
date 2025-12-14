#!/usr/bin/env python3
# trading_dashboard.py - VERSION CORRIGEE
# ============================================================================
# POINT D'ENTREE PRINCIPAL DU DASHBOARD - AVEC VERIFICATION
# ============================================================================

import os
import sys
import traceback
import warnings

# Supprimer les warnings
warnings.filterwarnings('ignore')

# Ajouter le chemin courant
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

print("=" * 80)
print("🚀 LANCEMENT DASHBOARD TRADING AI")
print("=" * 80)

try:
    # Vérifier les dépendances critiques
    print("🔍 Vérification des dépendances...")
    
    try:
        import streamlit
        print(f"✅ Streamlit v{streamlit.__version__}")
    except ImportError:
        print("❌ Streamlit non installé")
        print("   Installation: pip install streamlit")
        sys.exit(1)
    
    try:
        import torch
        print(f"✅ PyTorch v{torch.__version__}")
    except ImportError:
        print("⚠️ PyTorch non installé (nécessaire pour l'inférence)")
    
    try:
        import pandas as pd
        print(f"✅ Pandas v{pd.__version__}")
    except ImportError:
        print("❌ Pandas non installé")
        sys.exit(1)
    
    print("✅ Toutes les dépendances vérifiées")
    print("=" * 80)
    
    # Vérifier la structure
    print("📁 Vérification structure...")
    
    required_dirs = ["dashboard", "AI", "data", "portfolio"]
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✅ {dir_name}/")
        else:
            print(f"❌ {dir_name}/ - MANQUANT")
    
    print("=" * 80)
    
    # Lancer l'application
    print("🎯 Lancement de l'application...")
    
    from dashboard.dashboard_app import TradingDashboardApp
    
    app = TradingDashboardApp()
    app.run()
    
except ImportError as e:
    print(f"❌ Erreur d'importation: {e}")
    print("\n💡 Solutions:")
    print("   1. Vérifiez votre structure de dossiers")
    print("   2. Installez les dépendances: pip install -r requirements.txt")
    print("   3. Vérifiez les chemins d'import")
    
    # Afficher la trace complète
    print("\n🔍 Traceback complet:")
    print(traceback.format_exc())
    
    # Essayer de lancer quand même avec Streamlit
    import streamlit as st
    st.error(f"Erreur d'importation: {str(e)[:100]}")
    st.code(traceback.format_exc())
    
except Exception as e:
    print(f"❌ Erreur inattendue: {e}")
    print(traceback.format_exc())
    
    # Afficher dans Streamlit
    import streamlit as st
    st.error(f"Erreur critique: {str(e)[:200]}")
    with st.expander("Détails de l'erreur"):
        st.code(traceback.format_exc())