#!/usr/bin/env python3
"""
Baseline GraphSAGE Reproduction
===============================
Verifies that the baseline GraphSAGE training code produces identical metrics
under the exact 8-fold spatial Leave-One-Zone-Out (LOZO) validation scheme.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected

# Seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, '../../..'))
EXPORT_DIR = os.path.join(REPO_ROOT, 'export')
OUTPUT_DIR = BASE_DIR

class GraphSAGENet(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr='mean')
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.fc = nn.Linear(hidden_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.conv2(h, edge_index)
        h = F.relu(h)
        h = self.dropout(h)
        out = self.fc(h).squeeze(-1)
        return out

def compute_metrics(y_true, y_prob, threshold=0.5):
    auc = roc_auc_score(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    cutoff_20 = np.percentile(y_prob, 80)
    top20_mask = y_prob >= cutoff_20
    pos_total = y_true.sum()
    top20_pos = y_true[top20_mask].sum()
    top20_capture_rate = (top20_pos / pos_total * 100.0) if pos_total > 0 else 0.0
    top20_precision = (top20_pos / top20_mask.sum() * 100.0) if top20_mask.sum() > 0 else 0.0
    
    return {
        'roc_auc': auc,
        'average_precision': ap,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'top20_capture_rate': top20_capture_rate,
        'top20_precision': top20_precision,
    }

def main():
    feat_file = os.path.join(EXPORT_DIR, 'feature_columns.txt')
    with open(feat_file, 'r') as f:
        feature_cols = [line.strip() for line in f if line.strip()]

    nodes_df = pd.read_csv(os.path.join(EXPORT_DIR, 'nodes.csv'))
    edges_df = pd.read_csv(os.path.join(EXPORT_DIR, 'edges.csv'), usecols=['src', 'dst'])

    bbmp_mask = nodes_df['zone'] != 'outside'
    bbmp_nodes = nodes_df[bbmp_mask].copy().reset_index(drop=True)
    zones = sorted(bbmp_nodes['zone'].unique().tolist())

    src_all = edges_df['src'].values
    dst_all = edges_df['dst'].values

    oof_predictions = np.zeros(len(bbmp_nodes))
    per_zone_records = []

    device = torch.device('cpu')

    for fold_idx, test_zone in enumerate(zones, 1):
        test_mask = (bbmp_nodes['zone'] == test_zone).values
        train_mask = ~test_mask
        
        train_df = bbmp_nodes[train_mask]
        test_df = bbmp_nodes[test_mask]
        
        n_train = len(train_df)
        n_test = len(test_df)
        n_train_pos = train_df['label'].sum()

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(train_df[feature_cols].values)
        X_test_scaled = scaler.transform(test_df[feature_cols].values)
        y_train = train_df['label'].values
        y_test = test_df['label'].values

        train_node_idx_set = set(train_df['node_idx'].values)
        test_node_idx_set = set(test_df['node_idx'].values)
        train_map = {orig: i for i, orig in enumerate(train_df['node_idx'].values)}
        test_map = {orig: i for i, orig in enumerate(test_df['node_idx'].values)}

        train_edge_filter = np.isin(src_all, list(train_node_idx_set)) & np.isin(dst_all, list(train_node_idx_set))
        train_src = np.array([train_map[s] for s in src_all[train_edge_filter]], dtype=np.int64)
        train_dst = np.array([train_map[d] for d in dst_all[train_edge_filter]], dtype=np.int64)
        train_edge_index = torch.tensor(np.stack([train_src, train_dst]), dtype=torch.long)
        train_edge_index = to_undirected(train_edge_index, num_nodes=n_train)

        test_edge_filter = np.isin(src_all, list(test_node_idx_set)) & np.isin(dst_all, list(test_node_idx_set))
        test_src = np.array([test_map[s] for s in src_all[test_edge_filter]], dtype=np.int64)
        test_dst = np.array([test_map[d] for d in dst_all[test_edge_filter]], dtype=np.int64)
        test_edge_index = torch.tensor(np.stack([test_src, test_dst]), dtype=torch.long)
        test_edge_index = to_undirected(test_edge_index, num_nodes=n_test)

        X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.float32)
        X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)

        sage = GraphSAGENet(in_channels=len(feature_cols), hidden_channels=64, dropout=0.2).to(device)
        optimizer = torch.optim.Adam(sage.parameters(), lr=0.005, weight_decay=1e-4)
        pos_weight_val = (len(y_train) - n_train_pos) / max(n_train_pos, 1)
        pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        sage.train()
        for epoch in range(1, 46):
            optimizer.zero_grad()
            logits = sage(X_train_t, train_edge_index)
            loss = criterion(logits, y_train_t)
            loss.backward()
            optimizer.step()

        sage.eval()
        with torch.no_grad():
            test_logits = sage(X_test_t, test_edge_index)
            sage_probs = torch.sigmoid(test_logits).cpu().numpy()

        oof_predictions[test_mask] = sage_probs
        metrics = compute_metrics(y_test, sage_probs)
        metrics['zone'] = test_zone
        metrics['model'] = 'Baseline_GraphSAGE_Repro'
        per_zone_records.append(metrics)
        print(f"Fold {fold_idx} ({test_zone:20s}): Capture={metrics['top20_capture_rate']:.2f}% | AUC={metrics['roc_auc']:.4f} | AP={metrics['average_precision']:.4f}")

    df_zone = pd.DataFrame(per_zone_records)
    df_zone.to_csv(os.path.join(OUTPUT_DIR, 'repro_per_zone_metrics.csv'), index=False)

    # Macro & Pooled
    y_all = bbmp_nodes['label'].values
    pooled_metrics = compute_metrics(y_all, oof_predictions)

    macro_auc = df_zone['roc_auc'].mean()
    macro_auc_std = df_zone['roc_auc'].std()
    macro_ap = df_zone['average_precision'].mean()
    macro_ap_std = df_zone['average_precision'].std()
    macro_cap = df_zone['top20_capture_rate'].mean()
    macro_cap_std = df_zone['top20_capture_rate'].std()

    print("\n" + "=" * 60)
    print("Baseline Reproduction Results:")
    print(f"Macro Top-20% Capture: {macro_cap:.2f}% ± {macro_cap_std:.2f}% (Target: 41.59% ± 11.08%)")
    print(f"Pooled Top-20% Capture: {pooled_metrics['top20_capture_rate']:.2f}% (Target: 41.57%)")
    print(f"Macro ROC-AUC:         {macro_auc:.4f} ± {macro_auc_std:.4f} (Target: 0.6798 ± 0.0743)")
    print(f"Pooled ROC-AUC:        {pooled_metrics['roc_auc']:.4f} (Target: 0.6734)")
    print(f"Macro AP:              {macro_ap:.4f} ± {macro_ap_std:.4f} (Target: 0.1016 ± 0.0370)")
    print(f"Pooled AP:             {pooled_metrics['average_precision']:.4f} (Target: 0.1001)")
    print("=" * 60)

if __name__ == '__main__':
    main()
