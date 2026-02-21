# AMD-CARD Research Progress

## 1. Global Context
*   **Project**: Adaptive Multi-scale Dynamic CARD (AMD-CARD)
*   **Status**: Phase 2 - Generalization Verification & Visualization
*   **Current Goal**: Verify performance across all ETT datasets and generate visualization for thesis.
*   **Last Updated**: 2026-02-21

## 2. Experiment Matrix

### 2.1 Long-term Forecasting (L=96, T=96)

| Dataset | Model Variant | Status | MSE | MAE | Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ETTh1** | Baseline (CARD) | [DONE] | 0.3946 | 0.3988 | Original Paper Repo Baseline |
| **ETTh1** | AMD-CARD (v4) | [DONE] | **0.3917** | **0.3982** | Dynamic Blend + CMR (Residual) |
| **ETTm1** | Baseline | [RUNNING] | - | - | Restarted (Unbuffered Log) |
| **ETTm1** | AMD-CARD | [PENDING] | - | - | |
| **ETTm2** | Baseline | [PENDING] | - | - | |
| **ETTm2** | AMD-CARD | [PENDING] | - | - | |
| **ETTh2** | Baseline | [PENDING] | - | - | |
| **ETTh2** | AMD-CARD | [PENDING] | - | - | |

## 3. Metric Log (Key Runs)
*   `Exp_Baseline_0`: ETTh1 Baseline, MSE=0.3946
*   `Exp_Full_Method_v4_Residual_0`: ETTh1 AMD-CARD, MSE=0.3917 (Current Best)

## 4. Artifacts & Deliverables
*   [ ] Visualization Data (`vis_data.npz`)
*   [ ] Dynamic Weight Heatmap
*   [ ] CMR Residual Plot
*   [ ] Thesis Latex Table

## 5. Next Steps
1.  Run `scripts/run_multidata_validation.ps1` to fill ETTm1/m2/h2 results. (Currently Running)
2.  Run `python scripts/vis_analysis.py` to generate comparison plots and metric charts (Output: `vis_outputs/`).
3.  Perform Sensitivity Analysis (`d_model` 256 vs 512).

## 6. Codebase & Usage
*   **Training Script**: `scripts/run_multidata_validation.ps1` - Runs Baseline and AMD-CARD on ETTm1, ETTm2, ETTh2.
*   **Visualization Script**: `scripts/vis_analysis.py` - Scans `results/` folder, computes MSE/MAE, and generates comparison plots.
*   **Models**: `models/CARD.py` - Contains `CARDformer`, `DynamicTokenBlend`, and `CASLayer`.
*   **Experiment**: `exp/exp_long_term_forecasting.py` - Main training loop and result saving.
*   **Results**:
    *   `results/`: Contains `.npy` files (pred, true, metrics).
    *   `test_results/`: Contains PDF plots generated during training.
    *   `vis_outputs/`: Output folder for `vis_analysis.py`.
