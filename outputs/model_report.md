# Collision risk predictor - model report

Autonomous SG 2026, AI & Aerospace track, Challenge #1 (ESA Kelvins Collision Avoidance data).

## Task framing

- One sample = one (event, CDM k) pair. Features for point k use **only CDMs 1..k** (time_to_tca >= that of CDM k). The target is the risk / tier of the event's **final CDM**.
- Prediction points: every CDM with time_to_tca >= 2 days except the final CDM: **108889 points from 11924 events**. 1,212 events have no CDM >= 2 d and 18 more have only their final CDM >= 2 d; these are dropped (see outputs/audit.md).
- Validation: 5 event-level folds, stratified on the final tier (all points of an event stay in one fold), random_state = 42. Every number below is out-of-fold. Test data was used once, for the final predictions.
- Leakage audit (outputs/leakage_audit.md): naive point-by-point recomputation, final-CDM perturbation, shuffle and truncation tests all pass.

## Key insight: Critical is driven by miss distance

Of the **908** training events whose final tier is Critical, **895** are Critical only because miss_distance < 1 km, **10** because of both conditions, and only **3** because risk >= -4 alone. Predicting the final tier is therefore mostly about predicting whether the final miss distance falls below 1 km (and 5 km for Elevated), not about predicting log10 Pc. A risk regressor converted to a tier (M1) reproduces the latest-CDM rule exactly, because its predictions almost never cross -6 or -4.

## Chosen configuration

- **Tier and probabilities:** CatBoost multiclass classifier on 59 rolling features, Optuna-tuned (`{'iterations': 800, 'depth': 4, 'learning_rate': 0.050094407387778116, 'l2_leaf_reg': 9.526701757528913, 'random_strength': 1.044155805323986, 'bagging_temperature': 0.06048191650132914, 'class_weight_power': 0.16864486107621962}`), sample weight = 1/(points per event) x class weight^0.17, probabilities calibrated by multinomial logistic regression on OOF predictions.
- **Decision rule (model):** Critical if prob_critical >= 0.130; otherwise Elevated if prob_elevated >= 0.385, else Safe. Thresholds were tuned on all OOF train predictions to maximise F2-Critical (TE: macro-F1).
- **predicted_risk:** LightGBM regressor on the final risk clipped at -10; predicted_pc = 10^predicted_risk.
- USE_PAST_RISK = False (it is unclear whether earlier `risk` values are allowed as input). INCLUDE_LT2_POINTS = False.
- Optuna: 24 trials (stopped early for time; best trial 10, OOF max-F2 0.7424 vs 0.7354 with the Phase 4 parameters).

## Final metrics vs baselines (out-of-fold)

Thresholds of the final model, the alternative rule and the tuned distance baseline are **cross-fitted**: fold f is scored with thresholds tuned on the other four folds.

### All prediction points (>= 2 d)

| model | F2_critical | recall_Critical | precision_Critical | F1_Critical | recall_Elevated | precision_Elevated | F1_Elevated | recall_Safe | precision_Safe | F1_Safe | macro_F1 | MAE_risk | MSE_risk | MAE_risk_high | MSE_risk_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Final model | 0.740 | 0.802 | 0.567 | 0.664 | 0.617 | 0.740 | 0.673 | 0.945 | 0.939 | 0.942 | 0.760 | 0.413 | 0.677 | 3.291 | 12.034 |
| Tuned M4, union rule | 0.739 | 0.804 | 0.558 | 0.658 | 0.613 | 0.739 | 0.670 | 0.944 | 0.939 | 0.941 | 0.757 | 0.413 | 0.677 | 3.291 | 12.034 |
| M4 argmax (Phase 4) | 0.703 | 0.714 | 0.665 | 0.688 | 0.746 | 0.657 | 0.699 | 0.910 | 0.952 | 0.930 | 0.772 | NaN | NaN | NaN | NaN |
| B1 persistence | 0.686 | 0.707 | 0.614 | 0.657 | 0.759 | 0.373 | 0.500 | 0.667 | 0.947 | 0.783 | 0.647 | 3.506 | 13.945 | 0.538 | 0.612 |
| B2 rule (1 km / 5 km) | 0.691 | 0.694 | 0.678 | 0.686 | 0.706 | 0.726 | 0.716 | 0.943 | 0.938 | 0.941 | 0.781 | NaN | NaN | NaN | NaN |
| Distance-only, tuned T2 | 0.735 | 0.799 | 0.556 | 0.656 | 0.615 | 0.741 | 0.672 | 0.943 | 0.938 | 0.941 | 0.756 | NaN | NaN | NaN | NaN |

### Latest available point per event (= the test scenario)

| model | F2_critical | recall_Critical | precision_Critical | F1_Critical | recall_Elevated | precision_Elevated | F1_Elevated | recall_Safe | precision_Safe | F1_Safe | macro_F1 | MAE_risk | MSE_risk | MAE_risk_high | MSE_risk_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Final model | 0.837 | 0.896 | 0.664 | 0.763 | 0.657 | 0.835 | 0.735 | 0.970 | 0.952 | 0.961 | 0.820 | 0.452 | 0.871 | 3.172 | 11.169 |
| Tuned M4, union rule | 0.835 | 0.897 | 0.656 | 0.757 | 0.654 | 0.835 | 0.733 | 0.970 | 0.953 | 0.961 | 0.817 | 0.452 | 0.871 | 3.172 | 11.169 |
| M4 argmax (Phase 4) | 0.802 | 0.812 | 0.766 | 0.788 | 0.774 | 0.747 | 0.760 | 0.948 | 0.963 | 0.955 | 0.835 | NaN | NaN | NaN | NaN |
| B1 persistence | 0.791 | 0.805 | 0.739 | 0.770 | 0.818 | 0.406 | 0.542 | 0.722 | 0.968 | 0.827 | 0.713 | 3.158 | 11.993 | 0.518 | 0.597 |
| B2 rule (1 km / 5 km) | 0.794 | 0.796 | 0.784 | 0.790 | 0.749 | 0.793 | 0.770 | 0.965 | 0.954 | 0.959 | 0.840 | NaN | NaN | NaN | NaN |
| Distance-only, tuned T2 | 0.838 | 0.910 | 0.636 | 0.749 | 0.644 | 0.821 | 0.722 | 0.965 | 0.954 | 0.959 | 0.810 | NaN | NaN | NaN | NaN |

Optimistic reference (not a headline number): with thresholds tuned and scored on the same OOF points, F2-Critical is 0.7427 for the final model and 0.7379 for the distance-only rule.

High-risk = events whose true final risk >= -6. MAE/MSE are on log10 Pc with both truth and prediction clipped at -10.

## Metrics by horizon

![metrics by horizon](metrics_by_horizon.png)

F2-Critical:

| model | overall | latest | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|---|---|
| Final model | 0.740 | 0.837 | 0.658 | 0.700 | 0.736 | 0.768 | 0.828 |
| Tuned M4, union rule | 0.739 | 0.835 | 0.657 | 0.699 | 0.733 | 0.767 | 0.825 |
| M4 argmax (Phase 4) | 0.703 | 0.802 | 0.604 | 0.647 | 0.699 | 0.743 | 0.810 |
| B1 persistence | 0.686 | 0.791 | 0.578 | 0.627 | 0.686 | 0.727 | 0.796 |
| B2 rule (1 km / 5 km) | 0.691 | 0.794 | 0.579 | 0.628 | 0.689 | 0.737 | 0.804 |
| Distance-only, tuned T2 | 0.735 | 0.838 | 0.647 | 0.695 | 0.728 | 0.765 | 0.826 |

Macro-F1:

| model | overall | latest | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|---|---|
| Final model | 0.760 | 0.820 | 0.686 | 0.724 | 0.755 | 0.786 | 0.836 |
| Tuned M4, union rule | 0.757 | 0.817 | 0.683 | 0.720 | 0.751 | 0.783 | 0.832 |
| M4 argmax (Phase 4) | 0.772 | 0.835 | 0.689 | 0.728 | 0.767 | 0.809 | 0.861 |
| B1 persistence | 0.647 | 0.713 | 0.587 | 0.612 | 0.643 | 0.666 | 0.715 |
| B2 rule (1 km / 5 km) | 0.781 | 0.840 | 0.698 | 0.735 | 0.774 | 0.815 | 0.867 |
| Distance-only, tuned T2 | 0.756 | 0.810 | 0.684 | 0.719 | 0.750 | 0.784 | 0.831 |

MAE of final risk (log10 Pc):

| model | overall | latest | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|---|---|
| Final model | 0.413 | 0.452 | 0.611 | 0.498 | 0.403 | 0.323 | 0.261 |
| Tuned M4, union rule | 0.413 | 0.452 | 0.611 | 0.498 | 0.403 | 0.323 | 0.261 |
| B1 persistence | 3.506 | 3.158 | 3.386 | 3.453 | 3.531 | 3.562 | 3.579 |

## First-warning lead time (events whose true final tier is Critical)

Lead time = time_to_tca at the start of the final uninterrupted run of Critical predictions that lasts until the event's latest point (>= 2 d). Median/mean over warned events; `warned_lead>=Xd` over all Critical events.

| model | critical_events | warned_at_latest_point | median_lead_days | mean_lead_days | warned_lead>=3d | warned_lead>=4d | warned_lead>=5d | warned_lead>=6d |
|---|---|---|---|---|---|---|---|---|
| Final model | 834 | 0.896 | 6.113 | 5.382 | 0.773 | 0.680 | 0.574 | 0.468 |
| Tuned M4, union rule | 834 | 0.897 | 6.117 | 5.385 | 0.776 | 0.682 | 0.574 | 0.469 |
| M4 argmax (Phase 4) | 834 | 0.812 | 5.775 | 5.253 | 0.688 | 0.598 | 0.496 | 0.382 |
| B1 persistence | 834 | 0.805 | 5.351 | 5.033 | 0.663 | 0.559 | 0.433 | 0.338 |
| B2 rule (1 km / 5 km) | 834 | 0.796 | 5.290 | 5.006 | 0.657 | 0.546 | 0.420 | 0.329 |
| Distance-only, tuned T2 | 834 | 0.910 | 6.014 | 5.329 | 0.783 | 0.681 | 0.571 | 0.457 |

## Confusion matrices (final model)

All points:

| index | pred Safe | pred Elevated | pred Critical |
|---|---|---|---|
| true Safe | 75330 | 3688 | 723 |
| true Elevated | 4463 | 13390 | 3838 |
| true Critical | 472 | 1007 | 5978 |

Latest point per event:

| index | pred Safe | pred Elevated | pred Critical |
|---|---|---|---|
| true Safe | 8666 | 226 | 39 |
| true Elevated | 402 | 1418 | 339 |
| true Critical | 32 | 55 | 747 |

## Top features (final CatBoost, PredictionValuesChange importance)

| feature | importance |
|---|---|
| log_md_over_5km | 11.59 |
| log_md_over_1km | 11.01 |
| log_md | 8.11 |
| log_md_max | 6.44 |
| miss_distance | 5.36 |
| relative_speed | 4.66 |
| max_risk_estimate_min | 4.06 |
| log_md_min | 3.89 |
| log_md_mean | 3.87 |
| log_md_at_tca | 3.53 |
| md_over_sigma | 2.33 |
| relative_position_r | 2.06 |
| time_to_tca | 1.90 |
| AP | 1.81 |
| relative_position_t | 1.70 |

## Other experiments

### M1b - predicting the final miss distance (Phase 4, event weighting)

`cross_caught` = among points whose final md lies on the other side of the boundary than the latest md, share predicted on the correct side; `false_cross` = share of non-crossing points wrongly crossed.

| model | horizon | MAE_log_md | cross_caught_1000m | false_cross_1000m | cross_caught_5000m | false_cross_5000m |
|---|---|---|---|---|---|---|
| B1_persistence | overall | 0.138 | 0.000 | 0.000 | 0.000 | 0.000 |
| B1_persistence | latest | 0.096 | 0.000 | 0.000 | 0.000 | 0.000 |
| B1_persistence | [6-7d] | 0.198 | 0.000 | 0.000 | 0.000 | 0.000 |
| B1_persistence | [5-6d] | 0.173 | 0.000 | 0.000 | 0.000 | 0.000 |
| B1_persistence | [4-5d] | 0.143 | 0.000 | 0.000 | 0.000 | 0.000 |
| B1_persistence | [3-4d] | 0.111 | 0.000 | 0.000 | 0.001 | 0.000 |
| B1_persistence | [2-3d] | 0.077 | 0.000 | 0.000 | 0.000 | 0.000 |
| M1b | overall | 0.133 | 0.320 | 0.011 | 0.197 | 0.017 |
| M1b | latest | 0.101 | 0.364 | 0.013 | 0.288 | 0.014 |
| M1b | [6-7d] | 0.186 | 0.314 | 0.015 | 0.193 | 0.023 |
| M1b | [5-6d] | 0.162 | 0.314 | 0.013 | 0.196 | 0.019 |
| M1b | [4-5d] | 0.137 | 0.320 | 0.011 | 0.208 | 0.018 |
| M1b | [3-4d] | 0.108 | 0.325 | 0.009 | 0.195 | 0.014 |
| M1b | [2-3d] | 0.081 | 0.338 | 0.008 | 0.193 | 0.013 |

The L2 distance regressor shrinks small distances upward, which lowers Critical recall (F2 0.612 overall vs 0.691 for B2).

### USE_PAST_RISK on vs off (Phase 4, F2-Critical, event weighting)

| model | past_risk_OFF overall | past_risk_OFF latest | past_risk_ON overall | past_risk_ON latest |
|---|---|---|---|---|
| B2_rule_latest | 0.691 | 0.794 | 0.691 | 0.794 |
| M1 | 0.691 | 0.794 | 0.691 | 0.794 |
| M2 | 0.668 | 0.775 | 0.667 | 0.771 |
| M4 | 0.703 | 0.802 | 0.702 | 0.798 |
| M3 | NaN | NaN | 0.691 | 0.794 |

Past risk does not improve the tier prediction (it mainly helps the risk MAE: M1 overall 0.364 vs 0.413).

### Not run (time limit)

Permutation-importance feature removal, probability ensembles, and the INCLUDE_LT2_POINTS experiment are implemented in src/optimize.py but were not run. Event weighting vs no weighting was compared in Phase 4 (differences <= 0.01 F2; event weighting slightly better), see outputs/phase4_models.md. Horizon-specific thresholds were checked on Phase 4 OOF predictions and gave no gain.

## Five points for the judges

1. **Honest, leakage-free rolling forecast.** A prediction is produced at every CDM using only the CDMs received so far; event-level 5-fold CV with cross-fitted calibration and thresholds; leakage tests pass.
2. **The physics of the label matters.** 895 of 908 Critical events are Critical because of the 1 km miss-distance rule, so the problem is mostly forecasting the final miss distance.
3. **A strong baseline.** A threshold on the latest miss distance already gives F2 0.691 (fixed 1 km) / 0.735 (tuned). The final model reaches **0.740 overall and 0.837 at the latest point** (B2: 0.794), with gains at every horizon. The margin over the tuned distance threshold is small.
4. **Earlier warnings.** 57% of Critical events are flagged continuously from >= 5 days before TCA (B2: 42%); 90% are flagged at the latest point (B2: 80%).
5. **Recall-first decision rule.** Calibrated probabilities plus an explicit F2-optimal threshold (Critical if prob_critical >= 0.130) make the false-alarm / missed-event trade-off a transparent, tunable choice for operators.

## Reproduce

```bash
.venv/bin/python -m src.train     # OOF evaluation, final training, this report
.venv/bin/python -m src.predict   # test predictions (outputs/test_predictions_*.csv)
```

Test prediction summary: outputs/test_summary.md.