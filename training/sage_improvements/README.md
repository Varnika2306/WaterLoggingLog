# Stage 1 GraphSAGE Improvement Campaign

This directory documents the controlled, multi-phase experimental campaign to improve the **Stage 1 GraphSAGE** model for predicting flood-prone road and drain network nodes across Bengaluru.

---

## 1. Verified Baseline Benchmarks (Ground Truth)

All benchmark numbers were verified directly from the recorded CSV files in `training/results/` and `training/pu_experiment/results/`:

| Model / Experiment | Macro Top-20% Capture | Pooled Top-20% Capture | Macro ROC-AUC | Pooled ROC-AUC | Macro AP | Pooled AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Class-Weighted LR** | $38.43\% \pm 11.00\%$ | $37.13\%$ | $0.6703 \pm 0.0741$ | $0.6608$ | $0.0940 \pm 0.0397$ | $0.0865$ |
| **Class-Weighted RF** | $38.84\% \pm 12.14\%$ | $38.08\%$ | $0.6663 \pm 0.0825$ | $0.6598$ | $0.1038 \pm 0.0359$ | $0.0983$ |
| **Class-Weighted GraphSAGE (Baseline)** | **$41.59\% \pm 11.08\%$** | **$41.57\%$** | **$0.6798 \pm 0.0743$** | **$0.6734$** | **$0.1016 \pm 0.0370$** | **$0.1001$** |
| **PU-Bagged GraphSAGE ($K=5, r=1:1$)** | **$42.29\% \pm 11.69\%$** | **$43.14\%$** | **$0.6855 \pm 0.0731$** | **$0.6759$** | **$0.1064 \pm 0.0428$** | **$0.1031$** |

### Baseline Reproduction
The baseline GraphSAGE model was reproduced with 100% numerical precision in `baseline_repro/run_baseline_repro.py`, yielding identical metrics:
- Macro Top-20% Capture: **$41.59\% \pm 11.08\%$**
- Pooled Top-20% Capture: **$41.57\%$**
- Macro ROC-AUC: **$0.6798 \pm 0.0743$**
- Macro AP: **$0.1016 \pm 0.0370$**

---

## 2. Controlled Experiment Progression & Findings

### Experiment A: Hydrological Features & Node Typing (`exp_a_features/`)
Evaluated 6 controlled feature representations across the identical 8 LOZO folds:
- **`F0_baseline`**: Raw 10 features, standard scaled ($41.59\%$ capture, $0.1016$ AP, $0.6798$ AUC).
- **`F1_is_drain`**: Adding a binary indicator `is_drain` to distinguish drain junctions from road segments yielded an immediate, universal lift: **$42.53\% \pm 11.78\%$** macro capture, **$0.1041$** macro AP, **$0.6835$** macro AUC.
- **`F2_heavy_tails`**: Compressing extreme positive skewness via $\log(1 + \text{upstream\_km2})$ (skewness $32.3 \rightarrow 9.2$) and $\sqrt{\text{dist\_to\_drain}}$ (skewness $1.51 \rightarrow 0.43$) stabilized gradients across diverse zones.
- **`F3c_has_depression`**: Recognizing that $90.5\%$ of all nodes have `depression_m == 0.0`, adding an explicit binary indicator `has_depression` ($\mathbb{I}[\text{depression\_m} > 0]$) alongside continuous depth unlocked the highest pooled capture (**$42.90\%$**), highest macro AP (**$0.1083 \pm 0.0448$**), and highest macro AUC (**$0.6873 \pm 0.0770$**).

### Experiment B: Architectural Ablation & Receptive Field (`exp_b_architecture/`)
Tested whether expanding layer depth, residual skip connections, and LayerNorm improved inductive ranking:
- **`B0_Standard_2L`**: **$42.21\% \pm 12.30\%$** macro capture, **$42.90\%$** pooled capture.
- **`B1_ResSAGE_2L`**: $41.43\% \pm 10.83\%$ macro capture, $42.21\%$ pooled capture.
- **`B2_ResSAGE_3L` (3 layers, 64d)**: Dropped sharply to **$39.37\% \pm 10.84\%$** macro capture, $0.0993$ AP.
- **`B3_ResSAGE_3L_128d` (3 layers, 128d)**: $40.35\%$ macro capture.
- **`B4_JKResSAGE_3L` (3 layers JK-Net)**: $40.93\%$ macro capture.

**Key Finding**: In an urban road network, waterlogging vulnerability is primarily governed by micro-topographical entrapment (sinks within 50–150m). Expanding message passing across 3 hops (500–800m) dilutes the acute local depression signal through graph over-smoothing across higher neighboring roads. The compact **2-layer architecture is optimal**.

### Experiment C: Neighborhood Aggregation Operators (`exp_c_aggregation/`)
Tested aggregation operators (`mean`, `max`, `sum`) on the winning 2-layer backbone:
- **`aggr='mean'`**: **$42.21\% \pm 12.30\%$** macro capture, **$42.90\%$** pooled capture, **$0.1083$** AP, **$0.6873$** AUC.
- **`aggr='max'`**: $41.22\% \pm 11.41\%$ macro capture, $42.29\%$ pooled capture.
- **`aggr='sum'`**: $40.18\% \pm 11.45\%$ macro capture, $41.36\%$ pooled capture.

**Key Finding**: `sum` aggregation exhibits degree bias (over-scoring high-degree intersections regardless of elevation), while `max` aggregation over-indexes on extreme neighbor anomalies. `mean` aggregation preserves the true spatial topographical gradient.

### Experiment D: Loss Objectives & Positive-Unlabelled Dynamics (`exp_d_loss/`)
Evaluated loss functions against the inherent Positive-Unlabelled label noise:
- **`D0_BCE_PosWeight` (Full pos_weight $\approx 17.7$)**: **$42.21\%$** macro capture, **$42.90\%$** pooled capture, **$0.1083$** AP.
- **`D1_BCE_DampedWeight` ($\sqrt{17.7} \approx 4.21$)**: Dropped to $40.38\%$ macro capture. Positives (5.3%) were overwhelmed by unlabelled nodes.
- **`D2_FocalLoss_g1` / `D3_FocalLoss_g2`**: Macro capture dropped to $39.83\%$ and $39.76\%$.
- **`D4_PU_MarginRanking`**: Macro capture dropped to $40.25\%$.

**Key Finding**: As hypothesized, pairwise ranking against unlabelled nodes injects severe false-negative gradient conflict when an unlabelled true flood point is sampled as a negative and pushed below a known positive. Full class-weighted BCE remains the most robust objective for rare-event bipartite ranking.

---

## 3. Leak-Free Balanced 2-Zone Inner-Validation Strategy

To avoid test-set leakage while eliminating single-zone instability, the final model (`train_final_improved_sage.py`) uses a **deterministic balanced 2-zone inner validation holdout**:
- For each outer test fold $k$, the 7 training zones are partitioned into:
  - **Inner Validation Zone A**: Median-sized peripheral zone (e.g. West or Yelahanka, ~15k nodes).
  - **Inner Validation Zone B**: Median-sized central zone (e.g. Rajarajeshwari Nagar or Bommanahalli, ~23k nodes).
  - **Inner Training Set**: Remaining 5 zones (~95,000 to ~107,000 nodes).
- Epoch checkpoint selection is governed by the inner validation capture rate and AP across the combined diverse validation zones, without ever touching the outer test zone.

---

## 4. Directory Structure

```
training/sage_improvements/
├── README.md                              # This comprehensive report
├── consolidate_results.py                 # Multi-experiment aggregator
├── train_final_improved_sage.py           # Production script for final improved model
├── baseline_repro/
│   ├── run_baseline_repro.py              # Exact 100% reproduction of original baseline
│   └── repro_per_zone_metrics.csv
├── exp_a_features/
│   ├── run_exp_a.py                       # Controlled feature transformations
│   ├── exp_a_summary.csv
│   └── exp_a_per_zone.csv
├── exp_b_architecture/
│   ├── run_exp_b.py                       # Layer depth, residuals, and LayerNorm ablations
│   ├── exp_b_summary.csv
│   └── exp_b_per_zone.csv
├── exp_c_aggregation/
│   ├── run_exp_c.py                       # Neighborhood aggregation operators (mean, max, sum)
│   ├── exp_c_summary.csv
│   └── exp_c_per_zone.csv
├── exp_d_loss/
│   ├── run_exp_d.py                       # Loss objectives (BCE, Focal, Margin Ranking)
│   ├── exp_d_summary.csv
│   └── exp_d_per_zone.csv
├── checkpoints/                           # Saved PyTorch model weights for 8 spatial folds
└── results/
    ├── consolidated_experiment_summary.csv
    └── per_zone_improved.csv
```
