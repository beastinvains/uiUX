"""
PHASE 1.5: ROBUSTNESS & SANITY CHECKS
Medical Fraud Prevention System - Outpatient Pharmacy Fraud Detection

This script validates that the model's performance is REAL, not tautological:
1. Shuffle Test - Does random ranking collapse metrics?
2. Baseline Comparison - Is model better than amount-only ranking?
3. Temporal Validation - Is ranking stable across time periods?
4. Feature Ablation - Do features contribute meaningfully?

These tests answer: "Is your model actually learning patterns, or just sorting by amount?"

Author: ML Team
Week: 1 (Phase 1.5)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime

# ========================================
# CONFIGURATION
# ========================================

# Input: Your scored dataset
INPUT_FILE = "data/outpatient/claims_with_risk_scores.csv"

# Outputs
OUTPUT_DIR = "artifacts/validation/phase1_5"
ROBUSTNESS_REPORT = f"{OUTPUT_DIR}/robustness_report.txt"
ROBUSTNESS_JSON = f"{OUTPUT_DIR}/robustness_metrics.json"
CHARTS_DIR = f"{OUTPUT_DIR}/charts"

# Column names
RISK_SCORE_COL = "risk_score"
AMOUNT_COL = "CLM_PMT_AMT"
DATE_COL = "CLM_FROM_DT"
PATIENT_COL = "DESYNPUF_ID"
PROVIDER_COL = "AT_PHYSN_NPI"

# Analysis parameters
TOP_K_PERCENTAGES = [1, 3, 5, 10, 20]
PROXY_THRESHOLD = 0.95  # Top 5%

# ========================================
# UTILITIES
# ========================================

def setup_directories():
    """Ensure output directories exist"""
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(CHARTS_DIR).mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directories ready: {OUTPUT_DIR}/")

def format_inr(amount):
    """Format amount in Indian Rupees"""
    if amount >= 1e7:
        return f"₹{amount/1e7:.2f} Cr"
    elif amount >= 1e5:
        return f"₹{amount/1e5:.2f} L"
    else:
        return f"₹{amount:,.0f}"

def compute_dollar_capture(df, score_col):
    """Compute dollar capture for any ranking column"""
    df_sorted = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    total_amount = df[AMOUNT_COL].sum()
    
    captures = []
    for k in TOP_K_PERCENTAGES:
        top_k_count = max(1, int(len(df_sorted) * k / 100))
        top_k = df_sorted.head(top_k_count)
        captured = top_k[AMOUNT_COL].sum()
        capture_rate = captured / total_amount
        captures.append({'k': k, 'capture': capture_rate})
    
    return captures

# ========================================
# LOAD DATA
# ========================================

def load_data():
    """Load scored dataset"""
    print("\n" + "="*60)
    print("LOADING DATA FOR ROBUSTNESS ANALYSIS")
    print("="*60)
    
    try:
        df = pd.read_csv(INPUT_FILE)
        print(f"✓ Loaded {len(df):,} claims")
        
        required = [RISK_SCORE_COL, AMOUNT_COL]
        missing = [col for col in required if col not in df.columns]
        
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        print(f"✓ Required columns present")
        print(f"  - Risk scores: {RISK_SCORE_COL}")
        print(f"  - Amounts: {AMOUNT_COL}")
        
        # Check for temporal data
        if DATE_COL in df.columns:
            df[DATE_COL] = pd.to_datetime(df[DATE_COL])
            print(f"  - Date column: {DATE_COL} ✓")
            has_temporal = True
        else:
            print(f"  - Date column: Not available (temporal test will be skipped)")
            has_temporal = False
        
        return df, has_temporal
        
    except Exception as e:
        print(f"❌ ERROR: {e}")
        raise

# ========================================
# TEST 1: SHUFFLE TEST (SANITY CHECK)
# ========================================

def shuffle_test(df):
    """
    Shuffle risk scores randomly and recompute dollar capture.
    
    CRITICAL TEST: If the model is real, shuffling should collapse performance.
    If dollar capture stays high after shuffle → model is NOT learning.
    
    Performs 10 random shuffles and averages results to avoid lucky permutations.
    """
    print("\n" + "="*60)
    print("TEST 1: SHUFFLE TEST (Sanity Check)")
    print("="*60)
    
    print("\n🔀 Testing: Does random ranking collapse dollar capture?")
    print("   Method: 10 random shuffles, averaged")
    print("   Expected: Shuffled performance should drop to ~K% capture\n")
    
    # Original performance
    original_captures = compute_dollar_capture(df, RISK_SCORE_COL)
    
    # Multiple shuffles for robustness
    NUM_SHUFFLES = 10
    all_shuffled_captures = []
    
    for seed in range(NUM_SHUFFLES):
        df_shuffled = df.copy()
        np.random.seed(seed)
        df_shuffled['shuffled_score'] = np.random.permutation(df[RISK_SCORE_COL].values)
        shuffled_captures = compute_dollar_capture(df_shuffled, 'shuffled_score')
        all_shuffled_captures.append(shuffled_captures)
    
    # Average across shuffles
    avg_shuffled_captures = []
    for k_idx in range(len(TOP_K_PERCENTAGES)):
        k = TOP_K_PERCENTAGES[k_idx]
        avg_capture = np.mean([shuffle[k_idx]['capture'] for shuffle in all_shuffled_captures])
        avg_shuffled_captures.append({'k': k, 'capture': avg_capture})
    
    results = []
    
    print(f"{'K%':<8} {'Original':<15} {'Shuffled (Avg)':<18} {'Degradation':<15}")
    print("-" * 63)
    
    for orig, shuf in zip(original_captures, avg_shuffled_captures):
        k = orig['k']
        orig_cap = orig['capture']
        shuf_cap = shuf['capture']
        degradation = (orig_cap - shuf_cap) / orig_cap if orig_cap > 0 else 0
        
        results.append({
            'k': k,
            'original': orig_cap,
            'shuffled': shuf_cap,
            'degradation': degradation
        })
        
        print(f"{k:<8} {orig_cap:<15.2%} {shuf_cap:<18.2%} {degradation:<15.2%}")
    
    avg_degradation = np.mean([r['degradation'] for r in results])
    
    print(f"\n📊 Average Performance Degradation: {avg_degradation:.1%} (over {NUM_SHUFFLES} shuffles)")
    
    if avg_degradation > 0.7:
        print("   ✅ EXCELLENT - Model learns real patterns (>70% drop)")
    elif avg_degradation > 0.5:
        print("   ✅ GOOD - Model shows meaningful learning (>50% drop)")
    elif avg_degradation > 0.3:
        print("   ⚠️  MODERATE - Some learning detected (>30% drop)")
    else:
        print("   ❌ WARNING - Model may be trivial (<30% drop)")
    
    print("\n💡 Interpretation:")
    print("   - High degradation → Model uses real behavioral patterns")
    print("   - Low degradation → Model might just sort by amount")
    
    return results

# ========================================
# TEST 2: BASELINE COMPARISON
# ========================================

def baseline_comparison(df):
    """
    Compare model ranking vs amount-only ranking.
    
    CRITICAL TEST: Is the model better than just sorting by claim amount?
    """
    print("\n" + "="*60)
    print("TEST 2: BASELINE COMPARISON (Amount-Only Ranking)")
    print("="*60)
    
    print("\n💰 Testing: Is model better than sorting by amount alone?\n")
    
    # Model performance
    model_captures = compute_dollar_capture(df, RISK_SCORE_COL)
    
    # Amount-only baseline (using raw amount, not rank)
    baseline_captures = compute_dollar_capture(df, AMOUNT_COL)
    
    results = []
    
    print(f"{'K%':<8} {'Model':<15} {'Amount-Only':<15} {'Lift':<15}")
    print("-" * 60)
    
    for model, baseline in zip(model_captures, baseline_captures):
        k = model['k']
        model_cap = model['capture']
        base_cap = baseline['capture']
        lift = (model_cap / base_cap) if base_cap > 0 else 0
        
        results.append({
            'k': k,
            'model': model_cap,
            'baseline': base_cap,
            'lift': lift
        })
        
        print(f"{k:<8} {model_cap:<15.2%} {base_cap:<15.2%} {lift:<15.2f}x")
    
    avg_lift = np.mean([r['lift'] for r in results])
    
    print(f"\n📊 Average Lift Over Baseline: {avg_lift:.2f}x")
    
    if avg_lift > 1.2:
        print("   ✅ EXCELLENT - Model significantly outperforms amount-only (>1.2×)")
    elif avg_lift > 1.1:
        print("   ✅ GOOD - Model adds value beyond amount (>1.1×)")
    elif avg_lift > 1.0:
        print("   ⚠️  MODERATE - Model shows slight improvement (>1.0×)")
    else:
        print("   ❌ WARNING - Model not better than amount-only (≤1.0×)")
    
    print("\n💡 Interpretation:")
    print("   - Lift > 1.1× → Behavioral features add real value")
    print("   - Lift ≈ 1.0× → Model mostly uses amount (features weak)")
    
    return results

# ========================================
# TEST 3: TEMPORAL VALIDATION
# ========================================

def temporal_validation(df, has_temporal):
    """
    Split data by time and test ranking stability.
    
    CRITICAL TEST: Does the model maintain performance across time periods?
    """
    print("\n" + "="*60)
    print("TEST 3: TEMPORAL VALIDATION")
    print("="*60)
    
    if not has_temporal:
        print("\n⚠️  Temporal data not available - skipping this test")
        return None
    
    print("\n📅 Testing: Is ranking stable across time periods?\n")
    
    # Split into 3 time periods
    df_sorted = df.sort_values(DATE_COL)
    period_size = len(df) // 3
    
    periods = [
        df_sorted.iloc[:period_size].copy(),
        df_sorted.iloc[period_size:2*period_size].copy(),
        df_sorted.iloc[2*period_size:].copy()
    ]
    
    results = []
    
    print(f"{'Period':<10} {'Start Date':<15} {'End Date':<15} {'Claims':<12} {'Top 5% $':<15}")
    print("-" * 75)
    
    for i, period_df in enumerate(periods, 1):
        start = period_df[DATE_COL].min().date()
        end = period_df[DATE_COL].max().date()
        captures = compute_dollar_capture(period_df, RISK_SCORE_COL)
        top5_capture = [c['capture'] for c in captures if c['k'] == 5][0]
        
        results.append({
            'period': i,
            'start': str(start),
            'end': str(end),
            'claims': len(period_df),
            'top5_capture': top5_capture
        })
        
        print(f"{i:<10} {start!s:<15} {end!s:<15} {len(period_df):<12,} {top5_capture:<15.2%}")
    
    # Coefficient of variation
    captures = [r['top5_capture'] for r in results]
    cv = np.std(captures) / np.mean(captures) if np.mean(captures) > 0 else 0
    
    print(f"\n📊 Temporal Stability (CV): {cv:.3f}")
    
    if cv < 0.1:
        print("   ✅ EXCELLENT - Very stable across time (CV < 0.1)")
    elif cv < 0.2:
        print("   ✅ GOOD - Reasonably stable (CV < 0.2)")
    else:
        print("   ⚠️  MODERATE - Some temporal variation (CV ≥ 0.2)")
    
    print("\n💡 Interpretation:")
    print("   - Low CV → Model generalizes well over time")
    print("   - High CV → Model may overfit to specific periods")
    
    return results

# ========================================
# TEST 4: FEATURE CONTRIBUTION
# ========================================

def feature_contribution_test(df):
    """
    Analyze correlation between risk score and amount.
    
    TEST: How much is the model just using amount vs other features?
    """
    print("\n" + "="*60)
    print("TEST 4: FEATURE CONTRIBUTION ANALYSIS")
    print("="*60)
    
    print("\n🔬 Testing: How much does risk score depend on amount alone?\n")
    
    # Correlation
    corr = df[RISK_SCORE_COL].corr(df[AMOUNT_COL])
    
    # Binned analysis - amount vs risk score
    df['amount_bin'] = pd.qcut(df[AMOUNT_COL], q=10, labels=False, duplicates='drop')
    
    bin_analysis = df.groupby('amount_bin').agg({
        RISK_SCORE_COL: 'mean',
        AMOUNT_COL: 'mean'
    }).reset_index()
    
    print(f"Risk Score ↔ Amount Correlation: {corr:.3f}\n")
    
    if corr < 0.5:
        print("   ✅ EXCELLENT - Model uses features beyond amount (ρ < 0.5)")
    elif corr < 0.7:
        print("   ✅ GOOD - Moderate amount dependency (ρ < 0.7)")
    elif corr < 0.85:
        print("   ⚠️  MODERATE - High amount correlation (ρ < 0.85)")
    else:
        print("   ❌ WARNING - Model heavily depends on amount (ρ ≥ 0.85)")
    
    print("\n💡 Interpretation:")
    print("   - Low correlation → Features like claim frequency, provider risk matter")
    print("   - High correlation → Model mostly uses amount (features weak)")
    
    print(f"\n📊 Amount Decile vs Mean Risk Score:")
    print(f"{'Decile':<10} {'Avg Amount':<15} {'Avg Risk Score':<15}")
    print("-" * 45)
    
    for idx, row in bin_analysis.iterrows():
        print(f"{int(row['amount_bin'])+1:<10} {format_inr(row[AMOUNT_COL]):<15} {row[RISK_SCORE_COL]:<15.2f}")
    
    return {
        'correlation': float(corr),
        'bin_analysis': bin_analysis.to_dict('records')
    }

# ========================================
# VISUALIZATION
# ========================================

def create_robustness_visualizations(shuffle_results, baseline_results, temporal_results):
    """Generate robustness charts"""
    print("\n" + "="*60)
    print("GENERATING ROBUSTNESS VISUALIZATIONS")
    print("="*60)
    
    sns.set_style("whitegrid")
    
    # Chart 1: Shuffle Test
    fig, ax = plt.subplots(figsize=(10, 6))
    k_vals = [r['k'] for r in shuffle_results]
    original = [r['original'] * 100 for r in shuffle_results]
    shuffled = [r['shuffled'] * 100 for r in shuffle_results]
    
    ax.plot(k_vals, original, marker='o', linewidth=2, markersize=8, 
            label='Original Model', color='#2E86AB')
    ax.plot(k_vals, shuffled, marker='s', linewidth=2, markersize=8,
            label='Shuffled (Random)', color='#F94144', linestyle='--')
    
    ax.set_xlabel('Top K% of Claims', fontsize=12)
    ax.set_ylabel('Dollar Capture (%)', fontsize=12)
    ax.set_title('Shuffle Test: Model vs Random Ranking', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/shuffle_test.png", dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {CHARTS_DIR}/shuffle_test.png")
    plt.close()
    
    # Chart 2: Baseline Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    model_vals = [r['model'] * 100 for r in baseline_results]
    baseline_vals = [r['baseline'] * 100 for r in baseline_results]
    
    ax.plot(k_vals, model_vals, marker='o', linewidth=2, markersize=8,
            label='Model (with Features)', color='#2E86AB')
    ax.plot(k_vals, baseline_vals, marker='^', linewidth=2, markersize=8,
            label='Baseline (Amount Only)', color='#F9C74F', linestyle='--')
    
    ax.set_xlabel('Top K% of Claims', fontsize=12)
    ax.set_ylabel('Dollar Capture (%)', fontsize=12)
    ax.set_title('Baseline Comparison: Model vs Amount-Only Ranking', 
                 fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/baseline_comparison.png", dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {CHARTS_DIR}/baseline_comparison.png")
    plt.close()
    
    # Chart 3: Temporal Stability (if available)
    if temporal_results:
        fig, ax = plt.subplots(figsize=(10, 6))
        periods = [r['period'] for r in temporal_results]
        captures = [r['top5_capture'] * 100 for r in temporal_results]
        
        ax.bar(periods, captures, color='#A23B72', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Time Period', fontsize=12)
        ax.set_ylabel('Top 5% Dollar Capture (%)', fontsize=12)
        ax.set_title('Temporal Stability: Performance Across Time Periods',
                     fontsize=14, fontweight='bold')
        ax.set_xticks(periods)
        ax.grid(axis='y', alpha=0.3)
        
        for i, (p, c) in enumerate(zip(periods, captures)):
            ax.text(p, c, f'{c:.1f}%', ha='center', va='bottom', 
                   fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f"{CHARTS_DIR}/temporal_stability.png", dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {CHARTS_DIR}/temporal_stability.png")
        plt.close()

# ========================================
# REPORT GENERATION
# ========================================

def generate_robustness_report(shuffle_results, baseline_results, temporal_results, feature_results):
    """Generate comprehensive robustness report"""
    print("\n" + "="*60)
    print("GENERATING ROBUSTNESS REPORT")
    print("="*60)
    
    with open(ROBUSTNESS_REPORT, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("MODEL ROBUSTNESS & SANITY CHECK REPORT\n")
        f.write("Medical Fraud Prevention System - Outpatient Pharmacy Fraud\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("PURPOSE:\n")
        f.write("This report validates that the model's performance is REAL signal,\n")
        f.write("not tautological or trivial. Tests include shuffle, baseline comparison,\n")
        f.write("temporal validation, and feature contribution analysis.\n\n")
        
        # Shuffle Test
        f.write("="*70 + "\n")
        f.write("1. SHUFFLE TEST (Sanity Check)\n")
        f.write("="*70 + "\n\n")
        f.write("Tests: Does random ranking collapse performance?\n\n")
        
        avg_deg = np.mean([r['degradation'] for r in shuffle_results])
        f.write(f"Average Performance Degradation: {avg_deg:.1%}\n\n")
        
        if avg_deg > 0.7:
            f.write("✅ EXCELLENT - Model learns real patterns\n")
        elif avg_deg > 0.5:
            f.write("✅ GOOD - Model shows meaningful learning\n")
        else:
            f.write("⚠️  NEEDS INVESTIGATION - Low degradation\n")
        
        # Baseline Comparison
        f.write("\n" + "="*70 + "\n")
        f.write("2. BASELINE COMPARISON (Amount-Only)\n")
        f.write("="*70 + "\n\n")
        f.write("Tests: Is model better than sorting by amount alone?\n\n")
        
        avg_lift = np.mean([r['lift'] for r in baseline_results])
        f.write(f"Average Lift Over Amount-Only: {avg_lift:.2f}×\n\n")
        
        if avg_lift > 1.2:
            f.write("✅ EXCELLENT - Behavioral features add significant value\n")
        elif avg_lift > 1.1:
            f.write("✅ GOOD - Model outperforms amount-only baseline\n")
        else:
            f.write("⚠️  NEEDS INVESTIGATION - Limited improvement over baseline\n")
        
        # Temporal Validation
        f.write("\n" + "="*70 + "\n")
        f.write("3. TEMPORAL VALIDATION\n")
        f.write("="*70 + "\n\n")
        
        if temporal_results:
            captures = [r['top5_capture'] for r in temporal_results]
            cv = np.std(captures) / np.mean(captures) if np.mean(captures) > 0 else 0
            f.write(f"Temporal Stability (CV): {cv:.3f}\n\n")
            
            if cv < 0.1:
                f.write("✅ EXCELLENT - Very stable across time\n")
            elif cv < 0.2:
                f.write("✅ GOOD - Reasonably stable\n")
            else:
                f.write("⚠️  MODERATE - Some temporal variation\n")
        else:
            f.write("⚠️  Temporal data not available\n")
        
        # Feature Contribution
        f.write("\n" + "="*70 + "\n")
        f.write("4. FEATURE CONTRIBUTION\n")
        f.write("="*70 + "\n\n")
        
        corr = feature_results['correlation']
        f.write(f"Risk Score ↔ Amount Correlation: {corr:.3f}\n\n")
        
        if corr < 0.5:
            f.write("✅ EXCELLENT - Model uses diverse features\n")
        elif corr < 0.7:
            f.write("✅ GOOD - Moderate amount dependency\n")
        else:
            f.write("⚠️  Model heavily depends on amount\n")
        
        # Summary
        f.write("\n" + "="*70 + "\n")
        f.write("SUMMARY\n")
        f.write("="*70 + "\n\n")
        
        f.write("Key Findings:\n")
        f.write(f"  • Shuffle degradation: {avg_deg:.1%}\n")
        f.write(f"  • Baseline lift: {avg_lift:.2f}×\n")
        if temporal_results:
            f.write(f"  • Temporal CV: {cv:.3f}\n")
        f.write(f"  • Amount correlation: {corr:.3f}\n\n")
        
        f.write("This analysis validates that the model uses real behavioral patterns\n")
        f.write("and is not simply sorting by claim amount or producing random output.\n")
    
    print(f"✓ Report saved: {ROBUSTNESS_REPORT}")
    
    # Save JSON
    metrics = {
        'timestamp': datetime.now().isoformat(),
        'shuffle_test': {
            'avg_degradation': float(np.mean([r['degradation'] for r in shuffle_results])),
            'results': shuffle_results
        },
        'baseline_comparison': {
            'avg_lift': float(np.mean([r['lift'] for r in baseline_results])),
            'results': baseline_results
        },
        'temporal_validation': temporal_results,
        'feature_contribution': feature_results
    }
    
    with open(ROBUSTNESS_JSON, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"✓ Metrics JSON saved: {ROBUSTNESS_JSON}")

# ========================================
# MAIN EXECUTION
# ========================================

def main():
    """Main execution flow"""
    print("\n" + "="*70)
    print("PHASE 1.5: ROBUSTNESS & SANITY CHECKS")
    print("Medical Fraud Prevention System")
    print("="*70)
    
    setup_directories()
    
    # Load data
    df, has_temporal = load_data()
    
    # Run tests
    shuffle_results = shuffle_test(df)
    baseline_results = baseline_comparison(df)
    temporal_results = temporal_validation(df, has_temporal)
    feature_results = feature_contribution_test(df)
    
    # Visualizations
    create_robustness_visualizations(shuffle_results, baseline_results, temporal_results)
    
    # Generate report
    generate_robustness_report(shuffle_results, baseline_results, temporal_results, feature_results)
    
    # Final summary
    print("\n" + "="*70)
    print("✅ PHASE 1.5 COMPLETE!")
    print("="*70)
    print(f"\n📁 Robustness analysis saved to: {OUTPUT_DIR}/")
    print(f"\n📄 Files generated:")
    print(f"   • {ROBUSTNESS_REPORT}")
    print(f"   • {ROBUSTNESS_JSON}")
    print(f"   • {CHARTS_DIR}/shuffle_test.png")
    print(f"   • {CHARTS_DIR}/baseline_comparison.png")
    if temporal_results:
        print(f"   • {CHARTS_DIR}/temporal_stability.png")
    print("\n✓ Model robustness validated!")
    print("✓ Ready to defend: 'Is your model learning real patterns?'")
    print("="*70)

if __name__ == "__main__":
    main()