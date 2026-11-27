#!/usr/bin/env python3
"""
Experiment D: Loss Function & Ranking Objectives
================================================
Controlled evaluation of training loss functions on the best architecture & features:
  - D0_BCE_PosWeight: Standard BCEWithLogitsLoss with full pos_weight (~17.7)
  - D1_BCE_DampedWeight: Damped pos_weight = sqrt((N - P)/P) (~4.2) to mitigate PU false negative penalty
  - D2_FocalLoss_g1: Binary Focal Loss with gamma=1.0, alpha=0.75
  - D3_FocalLoss_g2: Binary Focal Loss with gamma=2.0, alpha=0.75
  - D4_PU_MarginRanking: Hybrid BCE + PU Pairwise Margin Ranking regularizer (margin=0.2, weight=0.1)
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

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, '../../..'))
EXPORT_DIR = os.path.join(REPO_ROOT, 'export')
OUTPUT_DIR = BASE_DIR

class SAGENet2L(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, dropout=0.2, aggr='mean'):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr=aggr)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr=aggr)
        self.fc = nn.Linear(hidden_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.conv2(h, edge_index)
        h = F.relu(h)
        h = self.dropout(h)
        return self.fc(h).squeeze(-1)

class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * ((1 - p_t) ** self.gamma)
        return (focal_weight * bce).mean()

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

def build_winning_features(df):
    base_cols = [
        'elev_m', 'slope_deg', 'depression_m', 'upstream_km2',
        'twi', 'hand_m', 'tpi300_m', 'tpi1000_m',
        'dist_to_official_drain_m', 'drain_density_500m'
    ]
    feat_df = df[base_cols].copy()
    feat_df['upstream_km2'] = np.log1p(np.maximum(feat_df['upstream_km2'], 0))
    feat_df['dist_to_official_drain_m'] = np.sqrt(np.maximum(feat_df['dist_to_official_drain_m'], 0))
    feat_df['has_depression'] = (feat_df['depression_m'] > 0).astype(float)
    feat_df['is_drain'] = df['orig_id'].str.startswith('drain:').astype(float).values
    return feat_df.values

def run_experiment_d(loss_name, nodes_df, edges_df, zones, src_all, dst_all):
    print(f"\n=======================================================")
    print(f"Running Experiment D: Loss Variant '{loss_name}'")
    print(f"=======================================================")
    
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = torch.device('cpu')
    
    oof_predictions = np.zeros(len(nodes_df))
    per_zone_records = []
    
    for fold_idx, test_zone in enumerate(zones, 1):
        t0_fold = time.time()
        test_mask = (nodes_df['zone'] == test_zone).values
        train_mask = ~test_mask
        
        train_df = nodes_df[train_mask]
        test_df = nodes_df[test_mask]
        
        n_train = len(train_df)
        n_test = len(test_df)
        n_train_pos = train_df['label'].sum()

        X_train_raw = build_winning_features(train_df)
        X_test_raw = build_winning_features(test_df)
        y_train = train_df['label'].values
        y_test = test_df['label'].values

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)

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

        in_channels = X_train_raw.shape[1]
        model = SAGENet2L(in_channels, hidden_channels=64, dropout=0.2, aggr='mean').to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

        raw_pos_ratio = (len(y_train) - n_train_pos) / max(n_train_pos, 1)

        if loss_name == 'D0_BCE_PosWeight':
            pos_weight = torch.tensor([raw_pos_ratio], dtype=torch.float32).to(device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        elif loss_name == 'D1_BCE_DampedWeight':
            damped_weight = np.sqrt(raw_pos_ratio)
            pos_weight = torch.tensor([damped_weight], dtype=torch.float32).to(device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        elif loss_name == 'D2_FocalLoss_g1':
            criterion = BinaryFocalLoss(alpha=0.75, gamma=1.0)
        elif loss_name == 'D3_FocalLoss_g2':
            criterion = BinaryFocalLoss(alpha=0.75, gamma=2.0)
        elif loss_name == 'D4_PU_MarginRanking':
            damped_weight = np.sqrt(raw_pos_ratio)
            bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([damped_weight], dtype=torch.float32).to(device))
            pos_indices = torch.tensor(np.where(y_train == 1)[0], dtype=torch.long)
            unlabelled_indices = torch.tensor(np.where(y_train == 0)[0], dtype=torch.long)
        else:
            raise ValueError(f"Unknown loss {loss_name}")

        model.train()
        for epoch in range(1, 46):
            optimizer.zero_grad()
            logits = model(X_train_t, train_edge_index)
            
            if loss_name == 'D4_PU_MarginRanking':
                loss_bce = bce_loss(logits, y_train_t)
                # Sample 2000 pairs
                n_pairs = 2000
                perm_pos = torch.randint(0, len(pos_indices), (n_pairs,))
                perm_unl = torch.randint(0, len(unlabelled_indices), (n_pairs,))
                s_pos = logits[pos_indices[perm_pos]]
                s_unl = logits[unlabelled_indices[perm_unl]]
                # Margin ranking: want s_pos > s_unl + margin
                loss_rank = F.relu(0.2 - (s_pos - s_unl)).mean()
                loss = loss_bce + 0.1 * loss_rank
            else:
                loss = criterion(logits, y_train_t)
                
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            test_logits = model(X_test_t, test_edge_index)
            sage_probs = torch.sigmoid(test_logits).cpu().numpy()

        oof_predictions[test_mask] = sage_probs
        metrics = compute_metrics(y_test, sage_probs)
        metrics['zone'] = test_zone
        metrics['loss_variant'] = loss_name
        per_zone_records.append(metrics)
        print(f"  Fold {fold_idx} ({test_zone:20s}): Capture={metrics['top20_capture_rate']:.2f}% | AUC={metrics['roc_auc']:.4f} | AP={metrics['average_precision']:.4f} ({time.time()-t0_fold:.1f}s)")

    df_zone = pd.DataFrame(per_zone_records)
    y_all = nodes_df['label'].values
    pooled = compute_metrics(y_all, oof_predictions)
    
    summary = {
        'loss_variant': loss_name,
        'macro_top20_capture': f"{df_zone['top20_capture_rate'].mean():.2f}% ± {df_zone['top20_capture_rate'].std():.2f}%",
        'pooled_top20_capture': f"{pooled['top20_capture_rate']:.2f}%",
        'macro_ap': f"{df_zone['average_precision'].mean():.4f} ± {df_zone['average_precision'].std():.4f}",
        'pooled_ap': f"{pooled['average_precision']:.4f}",
        'macro_roc_auc': f"{df_zone['roc_auc'].mean():.4f} ± {df_zone['roc_auc'].std():.4f}",
        'pooled_roc_auc': f"{pooled['roc_auc']:.4f}",
    }
    return summary, df_zone

def main():
    nodes_df = pd.read_csv(os.path.join(EXPORT_DIR, 'nodes.csv'))
    edges_df = pd.read_csv(os.path.join(EXPORT_DIR, 'edges.csv'), usecols=['src', 'dst'])

    bbmp_mask = nodes_df['zone'] != 'outside'
    bbmp_nodes = nodes_df[bbmp_mask].copy().reset_index(drop=True)
    zones = sorted(bbmp_nodes['zone'].unique().tolist())

    src_all = edges_df['src'].values
    dst_all = edges_df['dst'].values

    loss_variants = [
        'D0_BCE_PosWeight',
        'D1_BCE_DampedWeight',
        'D2_FocalLoss_g1',
        'D3_FocalLoss_g2',
        'D4_PU_MarginRanking',
    ]

    all_summaries = []
    all_zone_dfs = []

    for lv in loss_variants:
        summary, df_zone = run_experiment_d(lv, bbmp_nodes, edges_df, zones, src_all, dst_all)
        all_summaries.append(summary)
        all_zone_dfs.append(df_zone)

    summary_df = pd.DataFrame(all_summaries)
    summary_path = os.path.join(OUTPUT_DIR, 'exp_d_summary.csv')
    summary_df.to_csv(summary_path, index=False)

    all_zone_df = pd.concat(all_zone_dfs, ignore_index=True)
    zone_path = os.path.join(OUTPUT_DIR, 'exp_d_per_zone.csv')
    all_zone_df.to_csv(zone_path, index=False)

    print("\n" + "=" * 90)
    print("EXPERIMENT D: LOSS OBJECTIVE SUMMARY")
    print("=" * 90)
    print(summary_df[['loss_variant', 'macro_top20_capture', 'pooled_top20_capture', 'macro_ap', 'pooled_ap', 'macro_roc_auc', 'pooled_roc_auc']].to_string(index=False))

if __name__ == '__main__':
    main()
