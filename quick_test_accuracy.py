# quick_test_accuracy.py
"""
Test rapide d'accuracy sans entraînement complet
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import asyncio
from data.data_layer import db


async def test_symbol_accuracy(symbol: str, days: int = 30) -> Dict:
    """Test simple d'accuracy avec stratégie basique"""
    
    print(f"\n🔍 Test {symbol}...")
    
    # Charger les données
    await db.connect()
    data = await db.get_market_data(
        symbol=symbol,
        start_date=datetime.now() - timedelta(days=days*2),  # Double pour calcul
        end_date=datetime.now(),
        interval="1h"
    )
    await db.close()
    
    if len(data) < 50:
        return {'symbol': symbol, 'accuracy': 0, 'reason': 'insufficient_data'}
    
    # Préparer les données
    data = data.copy()
    data['returns'] = data['close'].pct_change()
    data['future_returns'] = data['returns'].shift(-1)  # Return suivant
    
    # Stratégies simples
    strategies = {
        # 1. Momentum simple
        'momentum_1': (data['returns'] > 0).astype(int),
        
        # 2. Momentum 3 périodes
        'momentum_3': (data['returns'].rolling(3).mean() > 0).astype(int),
        
        # 3. RSI simple
        'rsi_simple': (data['close'].rolling(14).mean() > data['close']).astype(int),
        
        # 4. Volume + Price
        'volume_price': ((data['volume'] > data['volume'].rolling(20).mean()) & 
                        (data['close'] > data['close'].rolling(5).mean())).astype(int),
    }
    
    results = {}
    
    for strategy_name, predictions in strategies.items():
        # Enlever les NaN
        valid_idx = ~predictions.isna() & ~data['future_returns'].isna()
        pred_clean = predictions[valid_idx]
        actual_clean = data['future_returns'][valid_idx]
        
        if len(pred_clean) < 10:
            continue
        
        # Calculer l'accuracy
        correct = ((pred_clean == 1) & (actual_clean > 0)).sum() + \
                 ((pred_clean == 0) & (actual_clean <= 0)).sum()
        accuracy = correct / len(pred_clean) if len(pred_clean) > 0 else 0
        
        results[strategy_name] = {
            'accuracy': accuracy * 100,
            'samples': len(pred_clean),
            'positive_rate': pred_clean.mean() * 100
        }
    
    # Meilleure stratégie
    if results:
        best_strategy = max(results.items(), key=lambda x: x[1]['accuracy'])
        return {
            'symbol': symbol,
            'best_strategy': best_strategy[0],
            'best_accuracy': best_strategy[1]['accuracy'],
            'all_strategies': results,
            'data_points': len(data),
            'avg_return': data['returns'].mean() * 100,
            'volatility': data['returns'].std() * 100
        }
    else:
        return {'symbol': symbol, 'accuracy': 0, 'reason': 'no_valid_strategies'}


async def main():
    """Test rapide d'accuracy"""
    
    symbols = ["AAPL", "MSFT", "GOOGL", "NVDA", "SPY", "BTC"]
    
    print("\n" + "="*80)
    print("🎯 TEST RAPIDE D'ACCURACY - STRATÉGIES SIMPLES")
    print("="*80)
    
    results = []
    
    for symbol in symbols:
        result = await test_symbol_accuracy(symbol, days=60)
        results.append(result)
        
        if 'best_accuracy' in result:
            print(f"✅ {symbol}: {result['best_accuracy']:.1f}% "
                  f"({result['best_strategy']}, {result['data_points']} points)")
        else:
            print(f"❌ {symbol}: {result.get('reason', 'failed')}")
    
    # Statistiques
    successful = [r for r in results if 'best_accuracy' in r]
    
    if successful:
        accuracies = [r['best_accuracy'] for r in successful]
        
        print(f"\n📊 RÉSULTATS:")
        print(f"   Symboles testés: {len(successful)}/{len(symbols)}")
        print(f"   Accuracy moyenne: {np.mean(accuracies):.1f}%")
        print(f"   Accuracy max: {np.max(accuracies):.1f}%")
        print(f"   Accuracy min: {np.min(accuracies):.1f}%")
        
        print(f"\n🎯 POUR L'IA:")
        print(f"   Objectif LSTM: {np.mean(accuracies) + 5:.1f}%+ (5% mieux que baseline)")
        print(f"   Cible réaliste: 60-65% avec 26 features")
        
        # Recommendations
        print(f"\n💡 RECOMMANDATIONS:")
        if np.mean(accuracies) < 55:
            print("   • Collecter PLUS de données (2 ans minimum)")
            print("   • Ajouter PLUS de features techniques")
            print("   • Utiliser classification binaire (↑/↓)")
        else:
            print("   • Bonne baseline! LSTM devrait performer encore mieux")
            print("   • Continuer avec 26 features")
            print("   • Ajouter early stopping")
    
    print("="*80)


if __name__ == "__main__":
    asyncio.run(main())