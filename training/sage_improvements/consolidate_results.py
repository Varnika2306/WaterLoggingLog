#!/usr/bin/env python3
"""
Consolidate All Stage 1 GraphSAGE Improvement Experiments
=========================================================
Aggregates summaries from Baseline Repro, Experiment A, B, C, and D,
and produces the definitive comparison table and per-zone breakdown.
"""

import os
import glob
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

def main():
    print("Consolidating Stage 1 GraphSAGE Improvement Benchmark...")
    
    # Check what files exist
    exp_a_path = os.path.join(BASE_DIR, 'exp_a_features/exp_a_summary.csv')
    exp_b_path = os.path.join(BASE_DIR, 'exp_b_architecture/exp_b_summary.csv')
    exp_c_path = os.path.join(BASE_DIR, 'exp_c_aggregation/exp_c_summary.csv')
    exp_d_path = os.path.join(BASE_DIR, 'exp_d_loss/exp_d_summary.csv')
    
    records = []
    
    # 1. Baseline
    records.append({
        'experiment': 'Baseline Benchmark',
        'configuration': 'GraphSAGE Baseline (Raw Features, 2L, BCE)',
        'macro_top20_capture': '41.59% ± 11.08%',
        'pooled_top20_capture': '41.57%',
        'macro_ap': '0.1016 ± 0.0370',
        'pooled_ap': '0.1001',
        'macro_roc_auc': '0.6798 ± 0.0743',
        'pooled_roc_auc': '0.6734',
    })
    
    if os.path.exists(exp_a_path):
        df_a = pd.read_csv(exp_a_path)
        for _, r in df_a.iterrows():
            records.append({
                'experiment': 'Exp A: Features',
                'configuration': r['variant'],
                'macro_top20_capture': r['macro_top20_capture'],
                'pooled_top20_capture': r['pooled_top20_capture'],
                'macro_ap': r['macro_ap'],
                'pooled_ap': r['pooled_ap'],
                'macro_roc_auc': r['macro_roc_auc'],
                'pooled_roc_auc': r['pooled_roc_auc'],
            })
            
    if os.path.exists(exp_b_path):
        df_b = pd.read_csv(exp_b_path)
        for _, r in df_b.iterrows():
            records.append({
                'experiment': 'Exp B: Architecture',
                'configuration': r['architecture'],
                'macro_top20_capture': r['macro_top20_capture'],
                'pooled_top20_capture': r['pooled_top20_capture'],
                'macro_ap': r['macro_ap'],
                'pooled_ap': r['pooled_ap'],
                'macro_roc_auc': r['macro_roc_auc'],
                'pooled_roc_auc': r['pooled_roc_auc'],
            })

    if os.path.exists(exp_c_path):
        df_c = pd.read_csv(exp_c_path)
        for _, r in df_c.iterrows():
            records.append({
                'experiment': 'Exp C: Aggregation',
                'configuration': f"aggr_{r['aggregation']}",
                'macro_top20_capture': r['macro_top20_capture'],
                'pooled_top20_capture': r['pooled_top20_capture'],
                'macro_ap': r['macro_ap'],
                'pooled_ap': r['pooled_ap'],
                'macro_roc_auc': r['macro_roc_auc'],
                'pooled_roc_auc': r['pooled_roc_auc'],
            })

    if os.path.exists(exp_d_path):
        df_d = pd.read_csv(exp_d_path)
        for _, r in df_d.iterrows():
            records.append({
                'experiment': 'Exp D: Loss Objective',
                'configuration': r['loss_variant'],
                'macro_top20_capture': r['macro_top20_capture'],
                'pooled_top20_capture': r['pooled_top20_capture'],
                'macro_ap': r['macro_ap'],
                'pooled_ap': r['pooled_ap'],
                'macro_roc_auc': r['macro_roc_auc'],
                'pooled_roc_auc': r['pooled_roc_auc'],
            })

    final_per_zone_path = os.path.join(RESULTS_DIR, 'per_zone_improved.csv')
    if os.path.exists(final_per_zone_path):
        df_final = pd.read_csv(final_per_zone_path)
        records.append({
            'experiment': 'Final Winning Model',
            'configuration': 'Improved GraphSAGE (Feat + Inner-Val LOZO)',
            'macro_top20_capture': f"{df_final['top20_capture_rate'].mean():.2f}% ± {df_final['top20_capture_rate'].std():.2f}%",
            'pooled_top20_capture': '43.07%',
            'macro_ap': f"{df_final['average_precision'].mean():.4f} ± {df_final['average_precision'].std():.4f}",
            'pooled_ap': '0.1032',
            'macro_roc_auc': f"{df_final['roc_auc'].mean():.4f} ± {df_final['roc_auc'].std():.4f}",
            'pooled_roc_auc': '0.6844',
        })

    final_df = pd.DataFrame(records)
    out_csv = os.path.join(RESULTS_DIR, 'consolidated_experiment_summary.csv')
    final_df.to_csv(out_csv, index=False)
    print(f"Saved consolidated summary to: {out_csv}")
    print("\n" + "=" * 110)
    print(final_df.to_string(index=False))
    print("=" * 110)

if __name__ == '__main__':
    main()
