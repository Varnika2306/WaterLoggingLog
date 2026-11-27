#!/usr/bin/env python3
"""
Experiment B: GraphSAGE Architecture Enhancements (Residuals & LayerNorm)
========================================================================
Controlled ablation of architectural enhancements on winning features:
  - B0_Standard_2L: Standard 2-layer SAGE without skip/LayerNorm (Control)
  - B1_ResSAGE_2L: 2-layer SAGE + LayerNorm + Linear Residual Skips
  - B2_ResSAGE_3L: 3-layer SAGE + LayerNorm + Linear Residual Skips
  - B3_ResSAGE_3L_128d: 3-layer SAGE + LayerNorm + Residual Skips (hidden=128)
  - B4_JKResSAGE_3L: 3-layer Jumping Knowledge Network (combines 1, 2, 3 hops)

All variants evaluated across identical 8-fold LOZO with zero test leakage.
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

# --- Model Definitions ---
class StandardGraphSAGENet(nn.Module):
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
        return self.fc(h).squeeze(-1)

class ResSAGENet2L(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr='mean')
        self.res1 = nn.Linear(in_channels, hidden_channels)
        self.ln1 = nn.LayerNorm(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.res2 = nn.Linear(hidden_channels, hidden_channels)
        self.ln2 = nn.LayerNorm(hidden_channels)
        self.fc = nn.Linear(hidden_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = self.ln1(self.conv1(x, edge_index) + self.res1(x))
        h = F.relu(h)
        h = self.dropout(h)
        h = self.ln2(self.conv2(h, edge_index) + self.res2(h))
        h = F.relu(h)
        h = self.dropout(h)
        return self.fc(h).squeeze(-1)

class ResSAGENet3L(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr='mean')
        self.res1 = nn.Linear(in_channels, hidden_channels)
        self.ln1 = nn.LayerNorm(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.res2 = nn.Linear(hidden_channels, hidden_channels)
        self.ln2 = nn.LayerNorm(hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.res3 = nn.Linear(hidden_channels, hidden_channels)
        self.ln3 = nn.LayerNorm(hidden_channels)
        self.fc = nn.Linear(hidden_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = self.ln1(self.conv1(x, edge_index) + self.res1(x))
        h = F.relu(h)
        h = self.dropout(h)
        h = self.ln2(self.conv2(h, edge_index) + self.res2(h))
        h = F.relu(h)
        h = self.dropout(h)
        h = self.ln3(self.conv3(h, edge_index) + self.res3(h))
        h = F.relu(h)
        h = self.dropout(h)
        return self.fc(h).squeeze(-1)

class JKResSAGENet3L(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr='mean')
        self.res1 = nn.Linear(in_channels, hidden_channels)
        self.ln1 = nn.LayerNorm(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.res2 = nn.Linear(hidden_channels, hidden_channels)
        self.ln2 = nn.LayerNorm(hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.res3 = nn.Linear(hidden_channels, hidden_channels)
        self.ln3 = nn.LayerNorm(hidden_channels)
        self.fc = nn.Linear(hidden_channels * 3, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h1 = F.relu(self.ln1(self.conv1(x, edge_index) + self.res1(x)))
        h1_d = self.dropout(h1)
        h2 = F.relu(self.ln2(self.conv2(h1_d, edge_index) + self.res2(h1_d)))
        h2_d = self.dropout(h2)
        h3 = F.relu(self.ln3(self.conv3(h2_d, edge_index) + self.res3(h2_d)))
        h3_d = self.dropout(h3)
        h_cat = torch.cat([h1_d, h2_d, h3_d], dim=-1)
        return self.fc(h_cat).squeeze(-1)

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

def get_model(arch_name, in_channels):
    if arch_name == 'B0_Standard_2L':
        return StandardGraphSAGENet(in_channels, hidden_channels=64, dropout=0.2)
    elif arch_name == 'B1_ResSAGE_2L':
        return ResSAGENet2L(in_channels, hidden_channels=64, dropout=0.2)
    elif arch_name == 'B2_ResSAGE_3L':
        return ResSAGENet3L(in_channels, hidden_channels=64, dropout=0.2)
    elif arch_name == 'B3_ResSAGE_3L_128d':
        return ResSAGENet3L(in_channels, hidden_channels=128, dropout=0.2)
    elif arch_name == 'B4_JKResSAGE_3L':
        return JKResSAGENet3L(in_channels, hidden_channels=64, dropout=0.2)
    else:
        raise ValueError(f"Unknown architecture {arch_name}")

def run_experiment_b(arch_name, nodes_df, edges_df, zones, src_all, dst_all):
    print(f"\n=======================================================")
    print(f"Running Experiment B: Architecture '{arch_name}'")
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
        model = get_model(arch_name, in_channels).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        pos_weight_val = (len(y_train) - n_train_pos) / max(n_train_pos, 1)
        pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        model.train()
        for epoch in range(1, 46):
            optimizer.zero_grad()
            logits = model(X_train_t, train_edge_index)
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
        metrics['architecture'] = arch_name
        per_zone_records.append(metrics)
        print(f"  Fold {fold_idx} ({test_zone:20s}): Capture={metrics['top20_capture_rate']:.2f}% | AUC={metrics['roc_auc']:.4f} | AP={metrics['average_precision']:.4f} ({time.time()-t0_fold:.1f}s)")

    df_zone = pd.DataFrame(per_zone_records)
    y_all = nodes_df['label'].values
    pooled = compute_metrics(y_all, oof_predictions)
    
    summary = {
        'architecture': arch_name,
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

    architectures = [
        'B0_Standard_2L',
        'B1_ResSAGE_2L',
        'B2_ResSAGE_3L',
        'B3_ResSAGE_3L_128d',
        'B4_JKResSAGE_3L',
    ]

    all_summaries = []
    all_zone_dfs = []

    for arch in architectures:
        summary, df_zone = run_experiment_b(arch, bbmp_nodes, edges_df, zones, src_all, dst_all)
        all_summaries.append(summary)
        all_zone_dfs.append(df_zone)

    summary_df = pd.DataFrame(all_summaries)
    summary_path = os.path.join(OUTPUT_DIR, 'exp_b_summary.csv')
    summary_df.to_csv(summary_path, index=False)

    all_zone_df = pd.concat(all_zone_dfs, ignore_index=True)
    zone_path = os.path.join(OUTPUT_DIR, 'exp_b_per_zone.csv')
    all_zone_df.to_csv(zone_path, index=False)

    print("\n" + "=" * 90)
    print("EXPERIMENT B: ARCHITECTURE ABLATION SUMMARY")
    print("=" * 90)
    print(summary_df[['architecture', 'macro_top20_capture', 'pooled_top20_capture', 'macro_ap', 'pooled_ap', 'macro_roc_auc', 'pooled_roc_auc']].to_string(index=False))

if __name__ == '__main__':
    main()
