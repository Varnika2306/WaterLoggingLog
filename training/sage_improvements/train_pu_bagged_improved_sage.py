#!/usr/bin/env python3
"""
Step 3: Leak-Free Inner-Validated PU-Bagged Improved GraphSAGE
==============================================================
Combines all verified Stage 1 improvements cleanly without inner-validation leakage:
  1. Engineered 12 Physical Features (F3c + is_drain):
     - is_drain indicator (distinguishing drain junctions from road segments)
     - log1p(upstream_km2) (heavy-tail compression)
     - sqrt(dist_to_official_drain_m) (variance stabilization)
     - has_depression binary indicator + raw depression_m (90.5% zero floor)
  2. Optimal 2-Layer GraphSAGE Backbone with mean aggregation (hidden=64, dropout=0.2)
  3. Strictly Leak-Free 2-Zone Inner Validation for Epoch Selection:
     - Outer 7 training zones are split into 5 inner-train + 2 inner-val zones
     - StandardScaler is fit STRICTLY on the 5 inner-train zones
     - Cross-boundary edges into the 2 inner-val zones are SEVERED
     - Best epoch is selected on the unseen 2 inner-val zones (25..55, step 5)
  4. PU-Bagging Ensemble (K=5 bags, r=1:1 balanced unlabelled subsampling):
     - Refit K=5 independent bags on all 7 outer training zones for `best_epoch` epochs
     - Average predicted probabilities inductively on the completely unseen 8th test zone
"""

import os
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
K_BAGS = 5
PU_RATIO = 1

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, '../..'))
EXPORT_DIR = os.path.join(REPO_ROOT, 'export')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
CHECKPOINTS_DIR = os.path.join(BASE_DIR, 'checkpoints_pu_improved')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)


class ImprovedGraphSAGENet(nn.Module):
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


def build_features(df):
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


def build_induced_edge_index(node_indices, src_all, dst_all):
    """Build undirected edge_index strictly on the induced subgraph of node_indices."""
    node_set = set(node_indices.tolist())
    node_map = {orig: i for i, orig in enumerate(node_indices.tolist())}
    mask = np.isin(src_all, list(node_set)) & np.isin(dst_all, list(node_set))
    s = np.array([node_map[x] for x in src_all[mask]], dtype=np.int64)
    d = np.array([node_map[x] for x in dst_all[mask]], dtype=np.int64)
    ei = torch.tensor(np.stack([s, d]), dtype=torch.long)
    return to_undirected(ei, num_nodes=len(node_indices))


def select_best_epoch_leak_free(train_df, val_zones, src_all, dst_all, fold_idx, device):
    """Strictly leak-free inner validation: fit scaler & graph on 5 inner-train zones only."""
    inner_val_mask = train_df['zone'].isin(val_zones).values
    inner_tr_df = train_df[~inner_val_mask].copy().reset_index(drop=True)
    inner_va_df = train_df[inner_val_mask].copy().reset_index(drop=True)

    scaler = StandardScaler()
    X_itr = scaler.fit_transform(build_features(inner_tr_df))
    X_iva = scaler.transform(build_features(inner_va_df))

    y_itr = inner_tr_df['label'].values
    y_iva = inner_va_df['label'].values

    ei_itr = build_induced_edge_index(inner_tr_df['node_idx'].values, src_all, dst_all)
    ei_iva = build_induced_edge_index(inner_va_df['node_idx'].values, src_all, dst_all)

    X_itr_t = torch.tensor(X_itr, dtype=torch.float32, device=device)
    X_iva_t = torch.tensor(X_iva, dtype=torch.float32, device=device)

    pos_idx = np.where(y_itr == 1)[0]
    unlab_idx = np.where(y_itr == 0)[0]
    rng = np.random.default_rng(RANDOM_SEED + fold_idx * 1000)
    sampled_unlab = rng.choice(unlab_idx, size=min(len(pos_idx) * PU_RATIO, len(unlab_idx)), replace=False)
    bag_idx = np.concatenate([pos_idx, sampled_unlab])
    bag_y = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(sampled_unlab))])

    bag_idx_t = torch.tensor(bag_idx, dtype=torch.long, device=device)
    bag_y_t = torch.tensor(bag_y, dtype=torch.float32, device=device)

    torch.manual_seed(RANDOM_SEED + fold_idx * 1000)
    model = ImprovedGraphSAGENet(in_channels=X_itr.shape[1], hidden_channels=64, dropout=0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()

    best_score = -1.0
    best_epoch = 40

    for epoch in range(1, 56):
        model.train()
        opt.zero_grad()
        logits = model(X_itr_t, ei_itr)
        loss = crit(logits[bag_idx_t], bag_y_t)
        loss.backward()
        opt.step()

        if epoch >= 25 and epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(model(X_iva_t, ei_iva)).cpu().numpy()
            vm = compute_metrics(y_iva, val_probs)
            score = vm['top20_capture_rate'] + 100.0 * vm['average_precision']
            if score > best_score:
                best_score = score
                best_epoch = epoch

    return best_epoch


def main():
    print("=" * 85, flush=True)
    print(f"Step 3: Leak-Free Inner-Val + PU-Bagged Improved GraphSAGE (K={K_BAGS}, r={PU_RATIO}:1)", flush=True)
    print("=" * 85, flush=True)

    nodes_df = pd.read_csv(os.path.join(EXPORT_DIR, 'nodes.csv'))
    edges_df = pd.read_csv(os.path.join(EXPORT_DIR, 'edges.csv'), usecols=['src', 'dst'])

    bbmp_nodes = nodes_df[nodes_df['zone'] != 'outside'].copy().reset_index(drop=True)
    zones = sorted(bbmp_nodes['zone'].unique().tolist())
    zone_counts = bbmp_nodes.groupby('zone').size().to_dict()

    src_all = edges_df['src'].values
    dst_all = edges_df['dst'].values

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Total BBMP nodes: {len(bbmp_nodes):,} | Zones: {len(zones)}", flush=True)

    oof_predictions = np.zeros(len(bbmp_nodes), dtype=np.float64)
    per_zone_records = []

    for fold_idx, test_zone in enumerate(zones, 1):
        t0 = time.time()
        test_mask = (bbmp_nodes['zone'] == test_zone).values
        train_df = bbmp_nodes[~test_mask].copy().reset_index(drop=True)
        test_df = bbmp_nodes[test_mask].copy().reset_index(drop=True)

        # 1. Leak-free 2-zone inner validation to pick optimal epoch count
        train_zones = [z for z in zones if z != test_zone]
        train_sorted = sorted(train_zones, key=lambda z: zone_counts[z])
        val_zones = [train_sorted[1], train_sorted[5]]
        best_epoch = select_best_epoch_leak_free(train_df, val_zones, src_all, dst_all, fold_idx, device)

        # 2. Refit K=5 PU-bagged ImprovedGraphSAGE on all 7 outer training zones
        scaler = StandardScaler()
        X_train = scaler.fit_transform(build_features(train_df))
        X_test = scaler.transform(build_features(test_df))
        y_train = train_df['label'].values
        y_test = test_df['label'].values

        train_ei = build_induced_edge_index(train_df['node_idx'].values, src_all, dst_all)
        test_ei = build_induced_edge_index(test_df['node_idx'].values, src_all, dst_all)

        X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
        X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)

        pos_idx = np.where(y_train == 1)[0]
        unlab_idx = np.where(y_train == 0)[0]

        bag_preds = []
        for b in range(K_BAGS):
            bag_seed = RANDOM_SEED + fold_idx * 100 + b
            rng = np.random.default_rng(bag_seed)
            sampled_unlab = rng.choice(unlab_idx, size=min(len(pos_idx) * PU_RATIO, len(unlab_idx)), replace=False)
            bag_idx = np.concatenate([pos_idx, sampled_unlab])
            bag_y = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(sampled_unlab))])

            bag_idx_t = torch.tensor(bag_idx, dtype=torch.long, device=device)
            bag_y_t = torch.tensor(bag_y, dtype=torch.float32, device=device)

            torch.manual_seed(bag_seed)
            model = ImprovedGraphSAGENet(in_channels=X_train.shape[1], hidden_channels=64, dropout=0.2).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
            crit = nn.BCEWithLogitsLoss()

            model.train()
            for _ in range(best_epoch):
                opt.zero_grad()
                logits = model(X_train_t, train_ei)
                loss = crit(logits[bag_idx_t], bag_y_t)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                probs_b = torch.sigmoid(model(X_test_t, test_ei)).cpu().numpy()
            bag_preds.append(probs_b)
            torch.save(model.state_dict(), os.path.join(CHECKPOINTS_DIR, f'pu_improved_sage_{test_zone}_bag{b}.pt'))

        ens_probs = np.mean(bag_preds, axis=0)
        oof_predictions[test_mask] = ens_probs

        m = compute_metrics(y_test, ens_probs)
        m['zone'] = test_zone
        m['model'] = f'PU_Bagged_Improved_GraphSAGE_K{K_BAGS}'
        m['selected_epoch'] = best_epoch
        per_zone_records.append(m)
        print(
            f"Fold {fold_idx} ({test_zone:20s}): Epoch={best_epoch:2d} | "
            f"Capture={m['top20_capture_rate']:.2f}% | AUC={m['roc_auc']:.4f} | "
            f"AP={m['average_precision']:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    df_zone = pd.DataFrame(per_zone_records)
    zone_csv = os.path.join(RESULTS_DIR, 'per_zone_pu_improved.csv')
    df_zone.to_csv(zone_csv, index=False)

    y_all = bbmp_nodes['label'].values
    pooled = compute_metrics(y_all, oof_predictions)

    oof_df = pd.DataFrame({
        'node_idx': bbmp_nodes['node_idx'].values,
        'orig_id': bbmp_nodes['orig_id'].values,
        'ward_id': bbmp_nodes['ward_id'].values,
        'zone': bbmp_nodes['zone'].values,
        'lat': bbmp_nodes['lat'].values,
        'lon': bbmp_nodes['lon'].values,
        'is_drain': bbmp_nodes['orig_id'].str.startswith('drain:').astype(int).values,
        'label': y_all,
        's1_prob': oof_predictions,
    })
    oof_df['s1_rank_pctl'] = oof_df['s1_prob'].rank(pct=True) * 100.0
    oof_csv = os.path.join(RESULTS_DIR, 'oof_node_predictions_pu_improved.csv')
    oof_df.to_csv(oof_csv, index=False)

    print("\n" + "=" * 95, flush=True)
    print("STEP 3 COMPARISON: PU-BAGGED IMPROVED GRAPHSAGE vs PREVIOUS STAGE 1 BENCHMARKS", flush=True)
    print("=" * 95, flush=True)
    print(f"{'Metric':<28s} | {'Single Improved':<20s} | {'PU-Bagged Raw':<18s} | {'PU-Bagged Improved':<20s}", flush=True)
    print("-" * 95, flush=True)
    print(f"{'Macro Top-20% Capture':<28s} | 42.65% ± 12.74%      | 42.29% ± 11.69%    | {df_zone['top20_capture_rate'].mean():.2f}% ± {df_zone['top20_capture_rate'].std():.2f}%", flush=True)
    print(f"{'Pooled Top-20% Capture':<28s} | 43.09%               | 43.14%             | {pooled['top20_capture_rate']:.2f}%", flush=True)
    print(f"{'Macro ROC-AUC':<28s} | 0.6891 ± 0.0734      | 0.6855 ± 0.0731    | {df_zone['roc_auc'].mean():.4f} ± {df_zone['roc_auc'].std():.4f}", flush=True)
    print(f"{'Pooled ROC-AUC':<28s} | 0.6844               | 0.6759             | {pooled['roc_auc']:.4f}", flush=True)
    print(f"{'Macro Average Precision':<28s} | 0.1056 ± 0.0408      | 0.1064 ± 0.0428    | {df_zone['average_precision'].mean():.4f} ± {df_zone['average_precision'].std():.4f}", flush=True)
    print(f"{'Pooled Average Precision':<28s} | 0.1031               | 0.1031             | {pooled['average_precision']:.4f}", flush=True)
    print("=" * 95, flush=True)
    print(f"Saved OOF predictions to {oof_csv}", flush=True)


if __name__ == '__main__':
    main()
