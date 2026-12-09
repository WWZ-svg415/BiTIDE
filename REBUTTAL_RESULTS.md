# Supplementary Results for the ICASSP Rebuttal

**BiTIDE: Bidirectional Time–Frequency and Deep Feature Interaction for RUL Prediction**

This page collects the experimental details and results referenced in the rebuttal, organized by the reviewer comments they address. All numbers below are produced by the final code in this repository.

---

## 1. Few-shot protocol and data usage (reviewers 733D, BC51)

Few-shot here means limited labeled source samples. This differs from standard supervised RUL training, where each bearing would need labels across its full run-to-failure trajectory, typically hundreds to thousands of time points.

### 1.1 PHM → TangSteel (industrial experiment)

Labeled run-to-failure data for the TangSteel bearing are scarce. We therefore use three PHM bearings as source domains, keeping from each the last 100 early-fault records and all rapid-degradation records.

| Role                          | Bearing   | Records used                             | Labeled samples |
| ----------------------------- | --------- | ---------------------------------------- | --------------- |
| Source                        | PHM B1_1  | last 100 early-fault + rapid-degradation | 151             |
| Source                        | PHM B1_3  | last 100 early-fault + rapid-degradation | 147             |
| Source                        | PHM B1_4  | last 100 early-fault + rapid-degradation | 188             |
| **Source total**              | —         | —                                        | **486**         |
| Target (unlabeled adaptation) | TangSteel | 100 pre-rapid-degradation records        | 0               |
| Target (test)                 | TangSteel | 1,326 records through failure            | —               |

### 1.2 XJTU battery (public validation)

BiTIDE is also validated on the public XJTU battery dataset, giving only 390 labeled source samples.

| Role                 | Battery      | Cycles |
| -------------------- | ------------ | ------ |
| Source (labeled)     | 2C_battery-1 | 390    |
| Unlabeled adaptation | 3C_battery-2 | 292    |
| Test                 | 3C_battery-1 | 299    |

---

## 2. Main results: three independent runs (reviewers 733D, BC51)

Reported as mean ± standard deviation over three runs.

| Dataset             | RMSE            | MAE              |
| ------------------- | --------------- | ---------------- |
| PHM → TangSteel     | 0.0737±0.0235   | 0.0663 ± 0.0354  |
| XJTU (3C_battery-1) | 0.0432 ± 0.0054 | 0.03399 ± 0.0035 |

## 3. Ablation: Enhancement and Feedback (reviewers 733D, BC51)

| Variant         | RMSE            | MAE             |
| --------------- | --------------- | --------------- |
| Full BiTIDE     | 0.0737±0.0235   | 0.0663 ± 0.0354 |
| w/o Enhancement | 0.1429 ± 0.0381 | 0.1192 ± 0.0387 |
| w/o Feedback    | 0.1175 ± 0.0097 | 0.0922 ± 0.0094 |



##
