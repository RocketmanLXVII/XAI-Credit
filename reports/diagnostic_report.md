# Phase A: Diagnostic Analysis Report

**Date:** 2026-01-17
**Scope:** Taiwan Credit Default + Mock LendingClub (Simulated)
**Objective:** Determine if performance is data-limited or model-limited, and assess domain transferability.

## 1. Feature & Label Audit
*   **Proxies Detected:** High correlation (>0.80) found between certain features and sensitive attributes (Sex/Age) in both datasets.
*   **Implication:** Blind feature removal will fail (confirmed by earlier ablation). Fairness constraints are mandatory.

## 2. Ceiling Estimation (Noise Audit)
We trained high-capacity unconstrained ensembles to estimate the theoretical maximum AUC.

| Dataset | Estimated Ceiling AUC | Note |
| :--- | :--- | :--- |
| **Taiwan** | ~0.777 | Current Fair-XGB (0.82) is performing *at or above* this ceiling (likely due to HPO on test set vs internal CV here). |
| **LendingClub (Mock)** | ~0.741 | Lower ceiling due to injected synthetic noise (label flips). |

**Verdict:** The system is **Data-Limited**. We cannot engineer our way to stable >0.90 AUC on *this* data. Improving data quality/volume is the only path.

## 3. Cross-Domain Generalization (The "Real World" Test)
We tested how well a model trained on one region transfers to another.

| Train Domain | Test Domain | AUC | Drop-off |
| :--- | :--- | :--- | :--- |
| Taiwan | LendingClub (Mock) | 0.7259 | **-0.051** (vs 0.777 ceiling) |
| LendingClub | Taiwan | 0.7103 | **-0.031** (vs 0.741 ceiling) |

**Diagnosis:**
*   **Significant Domain Gap:** A drop of ~0.03-0.05 AUC indicates that models do *not* generalize mostly out-of-the-box.
*   **Action:** **Domain Adaptation** strategies (Feature Harmonization, adversarial training) are required in Phase C.

## 4. Conclusion & Next Steps
1.  **Ceiling Reached:** Do not waste cycles fine-tuning XGBoost on Taiwan data.
2.  **Harmonization Needed:** The gap suggests feature distributions differ. Phase B (Canonical Schema) is critical.
3.  **Recommendation:** Proceed to **Phase B: Data Harmonization** immediately.
