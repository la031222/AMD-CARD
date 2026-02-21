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
| **ETTm1** | Baseline | [TODO] | - | - | |
| **ETTm1** | AMD-CARD | [TODO] | - | - | |
| **ETTm2** | Baseline | [TODO] | - | - | |
| **ETTm2** | AMD-CARD | [TODO] | - | - | |
| **ETTh2** | Baseline | [TODO] | - | - | |
| **ETTh2** | AMD-CARD | [TODO] | - | - | |

## 3. Metric Log (Key Runs)
*   `Exp_Baseline_0`: ETTh1 Baseline, MSE=0.3946
*   `Exp_Full_Method_v4_Residual_0`: ETTh1 AMD-CARD, MSE=0.3917 (Current Best)

## 4. Artifacts & Deliverables
*   [ ] Visualization Data (`vis_data.npz`)
*   [ ] Dynamic Weight Heatmap
*   [ ] CMR Residual Plot
*   [ ] Thesis Latex Table

## 5. Next Steps
1.  Run `scripts/run_multidata_validation.ps1` to fill ETTm1/m2/h2 results.
2.  Run `vis_analysis.py` to generate plots.
3.  Perform Sensitivity Analysis (`d_model` 256 vs 512).
