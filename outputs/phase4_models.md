# Phase 4 - models vs baselines (out-of-fold)

All numbers are out-of-fold on the 5 event-level folds (same folds for every model). `overall` = all prediction points (>= 2 d), `latest` = latest point per event (test scenario). `event_w` = sample weight 1/(points per event); `no_w` = unweighted.

## past_risk_OFF

### overall

| model | weighting | F2_critical | recall_Critical | precision_Critical | recall_Elevated | recall_Safe | macro_F1 | MAE_risk | MAE_risk_high | MAE_log_md |
|---|---|---|---|---|---|---|---|---|---|---|
| B1_persistence | - | 0.686 | 0.707 | 0.614 | 0.759 | 0.667 | 0.647 | 3.51 | 0.538 | 0.138 |
| B2_rule_latest | - | 0.691 | 0.694 | 0.678 | 0.706 | 0.943 | 0.781 | NaN | NaN | 0.138 |
| M1 | event_w | 0.691 | 0.694 | 0.678 | 0.706 | 0.943 | 0.781 | 0.413 | 3.29 | NaN |
| M1 | no_w | 0.691 | 0.694 | 0.678 | 0.706 | 0.943 | 0.781 | 0.386 | 3.45 | NaN |
| M1b | event_w | 0.612 | 0.582 | 0.77 | 0.707 | 0.954 | 0.772 | 0.413 | 3.29 | 0.133 |
| M1b | no_w | 0.599 | 0.566 | 0.779 | 0.71 | 0.953 | 0.769 | 0.386 | 3.45 | 0.134 |
| M2 | event_w | 0.668 | 0.66 | 0.706 | 0.724 | 0.935 | 0.776 | NaN | NaN | NaN |
| M2 | no_w | 0.666 | 0.657 | 0.706 | 0.713 | 0.939 | 0.775 | NaN | NaN | NaN |
| M4 | event_w | 0.703 | 0.714 | 0.665 | 0.746 | 0.91 | 0.772 | NaN | NaN | NaN |
| M4 | no_w | 0.698 | 0.707 | 0.664 | 0.732 | 0.919 | 0.773 | NaN | NaN | NaN |

### latest

| model | weighting | F2_critical | recall_Critical | precision_Critical | recall_Elevated | recall_Safe | macro_F1 | MAE_risk | MAE_risk_high | MAE_log_md |
|---|---|---|---|---|---|---|---|---|---|---|
| B1_persistence | - | 0.791 | 0.805 | 0.739 | 0.818 | 0.722 | 0.713 | 3.16 | 0.518 | 0.0962 |
| B2_rule_latest | - | 0.794 | 0.796 | 0.784 | 0.749 | 0.965 | 0.84 | NaN | NaN | 0.0962 |
| M1 | event_w | 0.794 | 0.796 | 0.784 | 0.749 | 0.965 | 0.84 | 0.452 | 3.17 | NaN |
| M1 | no_w | 0.794 | 0.796 | 0.784 | 0.749 | 0.965 | 0.84 | 0.462 | 3.33 | NaN |
| M1b | event_w | 0.7 | 0.673 | 0.836 | 0.732 | 0.976 | 0.82 | 0.452 | 3.17 | 0.101 |
| M1b | no_w | 0.677 | 0.644 | 0.855 | 0.738 | 0.976 | 0.816 | 0.462 | 3.33 | 0.104 |
| M2 | event_w | 0.775 | 0.769 | 0.801 | 0.746 | 0.968 | 0.837 | NaN | NaN | NaN |
| M2 | no_w | 0.773 | 0.766 | 0.803 | 0.744 | 0.966 | 0.835 | NaN | NaN | NaN |
| M4 | event_w | 0.802 | 0.812 | 0.766 | 0.774 | 0.948 | 0.835 | NaN | NaN | NaN |
| M4 | no_w | 0.798 | 0.806 | 0.767 | 0.762 | 0.95 | 0.832 | NaN | NaN | NaN |

### F2_critical by horizon (event_w)

| model | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|
| B1_persistence | 0.578 | 0.627 | 0.686 | 0.727 | 0.796 |
| B2_rule_latest | 0.579 | 0.628 | 0.689 | 0.737 | 0.804 |
| M1 | 0.579 | 0.628 | 0.689 | 0.737 | 0.804 |
| M1b | 0.447 | 0.522 | 0.616 | 0.685 | 0.756 |
| M2 | 0.562 | 0.602 | 0.67 | 0.712 | 0.78 |
| M4 | 0.604 | 0.647 | 0.699 | 0.743 | 0.81 |

### macro_F1 by horizon (event_w)

| model | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|
| B1_persistence | 0.587 | 0.612 | 0.643 | 0.666 | 0.715 |
| B2_rule_latest | 0.698 | 0.735 | 0.774 | 0.815 | 0.867 |
| M1 | 0.698 | 0.735 | 0.774 | 0.815 | 0.867 |
| M1b | 0.673 | 0.721 | 0.771 | 0.813 | 0.859 |
| M2 | 0.69 | 0.728 | 0.774 | 0.813 | 0.864 |
| M4 | 0.689 | 0.728 | 0.767 | 0.809 | 0.861 |

### MAE_risk by horizon (event_w)

| model | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|
| B1_persistence | 3.39 | 3.45 | 3.53 | 3.56 | 3.58 |
| M1 | 0.611 | 0.498 | 0.403 | 0.323 | 0.261 |
| M1b | 0.611 | 0.498 | 0.403 | 0.323 | 0.261 |

### MAE_log_md by horizon (event_w)

| model | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|
| B1_persistence | 0.198 | 0.173 | 0.143 | 0.111 | 0.0769 |
| B2_rule_latest | 0.198 | 0.173 | 0.143 | 0.111 | 0.0769 |
| M1b | 0.186 | 0.162 | 0.137 | 0.108 | 0.081 |

- Distance component (event_w): OOF MAE log10 md D_abs=0.1344, D_delta=0.1330 -> **D_delta**
- Distance component (no_w): OOF MAE log10 md D_abs=0.1356, D_delta=0.1342 -> **D_delta**

### Distance prediction: MAE and 1 km / 5 km boundary crossing (event_w)

`cross_caught` = among points whose final md is on the other side of the boundary than the latest md, share predicted on the correct side; `false_cross` = among non-crossing points, share where the prediction wrongly crosses.

| model | horizon | MAE_log_md | side_acc_1000m | true_cross_1000m | cross_caught_1000m | false_cross_1000m | side_acc_5000m | true_cross_5000m | cross_caught_5000m | false_cross_5000m |
|---|---|---|---|---|---|---|---|---|---|---|
| B1_persistence | overall | 0.138 | 0.957 | 4.72e+03 | 0 | 0 | 0.918 | 8.88e+03 | 0.000113 | 4e-05 |
| B1_persistence | latest | 0.0962 | 0.97 | 352 | 0 | 0 | 0.95 | 594 | 0 | 0 |
| B1_persistence | [6-7d] | 0.198 | 0.944 | 1.13e+03 | 0 | 0 | 0.881 | 2.38e+03 | 0 | 0.000113 |
| B1_persistence | [5-6d] | 0.173 | 0.947 | 1.13e+03 | 0 | 0 | 0.898 | 2.19e+03 | 0 | 0 |
| B1_persistence | [4-5d] | 0.143 | 0.955 | 991 | 0 | 0 | 0.916 | 1.82e+03 | 0 | 0 |
| B1_persistence | [3-4d] | 0.111 | 0.963 | 842 | 0 | 0 | 0.935 | 1.45e+03 | 0.000689 | 9.52e-05 |
| B1_persistence | [2-3d] | 0.0769 | 0.973 | 625 | 0 | 0 | 0.956 | 1.03e+03 | 0 | 0 |
| M1b | overall | 0.133 | 0.96 | 4.72e+03 | 0.32 | 0.0113 | 0.919 | 8.88e+03 | 0.197 | 0.017 |
| M1b | latest | 0.101 | 0.968 | 352 | 0.364 | 0.0135 | 0.951 | 594 | 0.288 | 0.0145 |
| M1b | [6-7d] | 0.186 | 0.947 | 1.13e+03 | 0.314 | 0.0153 | 0.884 | 2.38e+03 | 0.193 | 0.0232 |
| M1b | [5-6d] | 0.162 | 0.951 | 1.13e+03 | 0.314 | 0.0135 | 0.901 | 2.19e+03 | 0.196 | 0.0191 |
| M1b | [4-5d] | 0.137 | 0.958 | 991 | 0.32 | 0.0112 | 0.917 | 1.82e+03 | 0.208 | 0.0178 |
| M1b | [3-4d] | 0.108 | 0.966 | 842 | 0.325 | 0.00869 | 0.935 | 1.45e+03 | 0.195 | 0.0138 |
| M1b | [2-3d] | 0.081 | 0.974 | 625 | 0.338 | 0.00843 | 0.952 | 1.03e+03 | 0.193 | 0.0126 |

- M2 calibration (event_w): event_w, logloss_raw=0.3640, logloss_calibrated=0.3229, brier_crit_raw=0.0339, brier_crit_calibrated=0.0313
- M2 calibration (no_w): no_w, logloss_raw=0.3661, logloss_calibrated=0.3234, brier_crit_raw=0.0341, brier_crit_calibrated=0.0313

### First-warning lead time (true final tier Critical)

| model | weighting | critical_events | warned_at_latest_point | median_lead_days | mean_lead_days | warned_lead>=3d | warned_lead>=4d | warned_lead>=5d | warned_lead>=6d |
|---|---|---|---|---|---|---|---|---|---|
| B1_persistence | - | 834 | 0.805 | 5.35 | 5.03 | 0.663 | 0.559 | 0.433 | 0.338 |
| B2_rule_latest | - | 834 | 0.796 | 5.29 | 5.01 | 0.657 | 0.546 | 0.42 | 0.329 |
| M1 | event_w | 834 | 0.796 | 5.29 | 5.01 | 0.657 | 0.546 | 0.42 | 0.329 |
| M1 | no_w | 834 | 0.796 | 5.29 | 5.01 | 0.657 | 0.546 | 0.42 | 0.329 |
| M1b | event_w | 834 | 0.673 | 4.95 | 4.88 | 0.55 | 0.45 | 0.332 | 0.246 |
| M1b | no_w | 834 | 0.644 | 4.95 | 4.9 | 0.524 | 0.427 | 0.315 | 0.241 |
| M2 | event_w | 834 | 0.769 | 5.58 | 5.18 | 0.645 | 0.553 | 0.447 | 0.349 |
| M2 | no_w | 834 | 0.766 | 5.57 | 5.19 | 0.647 | 0.556 | 0.445 | 0.347 |
| M4 | event_w | 834 | 0.812 | 5.77 | 5.25 | 0.688 | 0.598 | 0.496 | 0.382 |
| M4 | no_w | 834 | 0.806 | 5.75 | 5.24 | 0.676 | 0.591 | 0.492 | 0.38 |

Confusion matrix of best model by overall F2 (M4, event_w), latest point:

| index | pred Safe | pred Elevated | pred Critical |
|---|---|---|---|
| true Safe | 8471 | 437 | 23 |
| true Elevated | 303 | 1672 | 184 |
| true Critical | 27 | 130 | 677 |

## past_risk_ON

### overall

| model | weighting | F2_critical | recall_Critical | precision_Critical | recall_Elevated | recall_Safe | macro_F1 | MAE_risk | MAE_risk_high | MAE_log_md |
|---|---|---|---|---|---|---|---|---|---|---|
| B1_persistence | - | 0.691 | 0.7 | 0.657 | 0.742 | 0.91 | 0.768 | 0.801 | 0.625 | 0.138 |
| B2_rule_latest | - | 0.691 | 0.7 | 0.657 | 0.742 | 0.91 | 0.768 | NaN | NaN | 0.138 |
| M1 | event_w | 0.691 | 0.694 | 0.678 | 0.706 | 0.943 | 0.781 | 0.364 | 3.22 | NaN |
| M1 | no_w | 0.691 | 0.694 | 0.678 | 0.706 | 0.943 | 0.781 | 0.348 | 3.31 | NaN |
| M1b | event_w | 0.617 | 0.587 | 0.777 | 0.708 | 0.955 | 0.775 | 0.364 | 3.22 | 0.133 |
| M1b | no_w | 0.6 | 0.568 | 0.78 | 0.708 | 0.954 | 0.77 | 0.348 | 3.31 | 0.134 |
| M2 | event_w | 0.667 | 0.657 | 0.708 | 0.728 | 0.936 | 0.778 | NaN | NaN | NaN |
| M2 | no_w | 0.666 | 0.656 | 0.709 | 0.717 | 0.94 | 0.777 | NaN | NaN | NaN |
| M3 | event_w | 0.691 | 0.694 | 0.678 | 0.706 | 0.943 | 0.781 | 0.366 | 3.24 | NaN |
| M3 | no_w | 0.691 | 0.694 | 0.678 | 0.706 | 0.943 | 0.781 | 0.349 | 3.35 | NaN |
| M3b | event_w | 0.617 | 0.587 | 0.777 | 0.708 | 0.955 | 0.775 | 0.366 | 3.24 | 0.133 |
| M3b | no_w | 0.6 | 0.568 | 0.78 | 0.707 | 0.955 | 0.77 | 0.349 | 3.35 | 0.134 |
| M4 | event_w | 0.702 | 0.713 | 0.663 | 0.754 | 0.908 | 0.772 | NaN | NaN | NaN |
| M4 | no_w | 0.699 | 0.709 | 0.662 | 0.739 | 0.917 | 0.773 | NaN | NaN | NaN |

### latest

| model | weighting | F2_critical | recall_Critical | precision_Critical | recall_Elevated | recall_Safe | macro_F1 | MAE_risk | MAE_risk_high | MAE_log_md |
|---|---|---|---|---|---|---|---|---|---|---|
| B1_persistence | - | 0.794 | 0.797 | 0.779 | 0.817 | 0.951 | 0.846 | 0.359 | 0.57 | 0.0962 |
| B2_rule_latest | - | 0.794 | 0.797 | 0.779 | 0.817 | 0.951 | 0.846 | NaN | NaN | 0.0962 |
| M1 | event_w | 0.794 | 0.796 | 0.784 | 0.75 | 0.965 | 0.84 | 0.376 | 3.04 | NaN |
| M1 | no_w | 0.794 | 0.796 | 0.784 | 0.749 | 0.965 | 0.84 | 0.388 | 3.15 | NaN |
| M1b | event_w | 0.711 | 0.685 | 0.838 | 0.732 | 0.976 | 0.824 | 0.376 | 3.04 | 0.101 |
| M1b | no_w | 0.683 | 0.65 | 0.856 | 0.732 | 0.976 | 0.817 | 0.388 | 3.15 | 0.104 |
| M2 | event_w | 0.771 | 0.764 | 0.801 | 0.759 | 0.968 | 0.839 | NaN | NaN | NaN |
| M2 | no_w | 0.768 | 0.761 | 0.797 | 0.752 | 0.968 | 0.837 | NaN | NaN | NaN |
| M3 | event_w | 0.794 | 0.796 | 0.784 | 0.749 | 0.965 | 0.84 | 0.374 | 3.04 | NaN |
| M3 | no_w | 0.794 | 0.796 | 0.784 | 0.749 | 0.965 | 0.84 | 0.386 | 3.16 | NaN |
| M3b | event_w | 0.711 | 0.685 | 0.838 | 0.732 | 0.976 | 0.824 | 0.374 | 3.04 | 0.101 |
| M3b | no_w | 0.683 | 0.65 | 0.856 | 0.732 | 0.976 | 0.817 | 0.386 | 3.16 | 0.104 |
| M4 | event_w | 0.798 | 0.805 | 0.772 | 0.791 | 0.951 | 0.84 | NaN | NaN | NaN |
| M4 | no_w | 0.802 | 0.809 | 0.775 | 0.782 | 0.952 | 0.84 | NaN | NaN | NaN |

### F2_critical by horizon (event_w)

| model | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|
| B1_persistence | 0.582 | 0.63 | 0.688 | 0.735 | 0.803 |
| B2_rule_latest | 0.582 | 0.63 | 0.688 | 0.735 | 0.803 |
| M1 | 0.579 | 0.628 | 0.689 | 0.737 | 0.804 |
| M1b | 0.456 | 0.524 | 0.618 | 0.68 | 0.771 |
| M2 | 0.558 | 0.609 | 0.668 | 0.709 | 0.775 |
| M3 | 0.579 | 0.628 | 0.689 | 0.737 | 0.804 |
| M3b | 0.456 | 0.524 | 0.618 | 0.68 | 0.771 |
| M4 | 0.599 | 0.654 | 0.701 | 0.74 | 0.804 |

### macro_F1 by horizon (event_w)

| model | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|
| B1_persistence | 0.682 | 0.719 | 0.762 | 0.805 | 0.862 |
| B2_rule_latest | 0.682 | 0.719 | 0.762 | 0.805 | 0.862 |
| M1 | 0.698 | 0.735 | 0.774 | 0.815 | 0.867 |
| M1b | 0.678 | 0.723 | 0.771 | 0.815 | 0.863 |
| M2 | 0.692 | 0.732 | 0.775 | 0.815 | 0.862 |
| M3 | 0.698 | 0.735 | 0.774 | 0.815 | 0.867 |
| M3b | 0.678 | 0.723 | 0.771 | 0.815 | 0.863 |
| M4 | 0.686 | 0.73 | 0.769 | 0.808 | 0.86 |

### MAE_risk by horizon (event_w)

| model | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|
| B1_persistence | 1.19 | 1.04 | 0.844 | 0.611 | 0.385 |
| M1 | 0.542 | 0.446 | 0.362 | 0.28 | 0.219 |
| M1b | 0.542 | 0.446 | 0.362 | 0.28 | 0.219 |
| M3 | 0.544 | 0.448 | 0.364 | 0.282 | 0.22 |
| M3b | 0.544 | 0.448 | 0.364 | 0.282 | 0.22 |

### MAE_log_md by horizon (event_w)

| model | [6-7d] | [5-6d] | [4-5d] | [3-4d] | [2-3d] |
|---|---|---|---|---|---|
| B1_persistence | 0.198 | 0.173 | 0.143 | 0.111 | 0.0769 |
| B2_rule_latest | 0.198 | 0.173 | 0.143 | 0.111 | 0.0769 |
| M1b | 0.186 | 0.162 | 0.136 | 0.108 | 0.0806 |
| M3b | 0.186 | 0.162 | 0.136 | 0.108 | 0.0806 |

- Distance component (event_w): OOF MAE log10 md D_abs=0.1345, D_delta=0.1330 -> **D_delta**
- Distance component (no_w): OOF MAE log10 md D_abs=0.1356, D_delta=0.1341 -> **D_delta**

### Distance prediction: MAE and 1 km / 5 km boundary crossing (event_w)

`cross_caught` = among points whose final md is on the other side of the boundary than the latest md, share predicted on the correct side; `false_cross` = among non-crossing points, share where the prediction wrongly crosses.

| model | horizon | MAE_log_md | side_acc_1000m | true_cross_1000m | cross_caught_1000m | false_cross_1000m | side_acc_5000m | true_cross_5000m | cross_caught_5000m | false_cross_5000m |
|---|---|---|---|---|---|---|---|---|---|---|
| B1_persistence | overall | 0.138 | 0.957 | 4.72e+03 | 0 | 0 | 0.918 | 8.88e+03 | 0.000113 | 4e-05 |
| B1_persistence | latest | 0.0962 | 0.97 | 352 | 0 | 0 | 0.95 | 594 | 0 | 0 |
| B1_persistence | [6-7d] | 0.198 | 0.944 | 1.13e+03 | 0 | 0 | 0.881 | 2.38e+03 | 0 | 0.000113 |
| B1_persistence | [5-6d] | 0.173 | 0.947 | 1.13e+03 | 0 | 0 | 0.898 | 2.19e+03 | 0 | 0 |
| B1_persistence | [4-5d] | 0.143 | 0.955 | 991 | 0 | 0 | 0.916 | 1.82e+03 | 0 | 0 |
| B1_persistence | [3-4d] | 0.111 | 0.963 | 842 | 0 | 0 | 0.935 | 1.45e+03 | 0.000689 | 9.52e-05 |
| B1_persistence | [2-3d] | 0.0769 | 0.973 | 625 | 0 | 0 | 0.956 | 1.03e+03 | 0 | 0 |
| M1b | overall | 0.133 | 0.96 | 4.72e+03 | 0.327 | 0.0109 | 0.919 | 8.88e+03 | 0.203 | 0.0169 |
| M1b | latest | 0.101 | 0.969 | 352 | 0.355 | 0.0124 | 0.951 | 594 | 0.29 | 0.0148 |
| M1b | [6-7d] | 0.186 | 0.948 | 1.13e+03 | 0.327 | 0.0148 | 0.884 | 2.38e+03 | 0.197 | 0.0232 |
| M1b | [5-6d] | 0.162 | 0.952 | 1.13e+03 | 0.324 | 0.0132 | 0.901 | 2.19e+03 | 0.198 | 0.0194 |
| M1b | [4-5d] | 0.136 | 0.959 | 991 | 0.32 | 0.0108 | 0.918 | 1.82e+03 | 0.206 | 0.0176 |
| M1b | [3-4d] | 0.108 | 0.966 | 842 | 0.33 | 0.00902 | 0.937 | 1.45e+03 | 0.218 | 0.0129 |
| M1b | [2-3d] | 0.0806 | 0.975 | 625 | 0.339 | 0.00741 | 0.952 | 1.03e+03 | 0.201 | 0.013 |

- M2 calibration (event_w): event_w, logloss_raw=0.3606, logloss_calibrated=0.3187, brier_crit_raw=0.0339, brier_crit_calibrated=0.0312
- M2 calibration (no_w): no_w, logloss_raw=0.3634, logloss_calibrated=0.3198, brier_crit_raw=0.0340, brier_crit_calibrated=0.0312

### First-warning lead time (true final tier Critical)

| model | weighting | critical_events | warned_at_latest_point | median_lead_days | mean_lead_days | warned_lead>=3d | warned_lead>=4d | warned_lead>=5d | warned_lead>=6d |
|---|---|---|---|---|---|---|---|---|---|
| B1_persistence | - | 834 | 0.797 | 5.31 | 5.02 | 0.659 | 0.55 | 0.423 | 0.332 |
| B2_rule_latest | - | 834 | 0.797 | 5.31 | 5.02 | 0.659 | 0.55 | 0.423 | 0.332 |
| M1 | event_w | 834 | 0.796 | 5.29 | 5.01 | 0.657 | 0.546 | 0.42 | 0.329 |
| M1 | no_w | 834 | 0.796 | 5.29 | 5.01 | 0.657 | 0.546 | 0.42 | 0.329 |
| M1b | event_w | 834 | 0.685 | 5 | 4.9 | 0.561 | 0.454 | 0.344 | 0.251 |
| M1b | no_w | 834 | 0.65 | 4.98 | 4.88 | 0.529 | 0.422 | 0.323 | 0.248 |
| M2 | event_w | 834 | 0.764 | 5.58 | 5.21 | 0.647 | 0.556 | 0.452 | 0.351 |
| M2 | no_w | 834 | 0.761 | 5.63 | 5.22 | 0.643 | 0.556 | 0.458 | 0.354 |
| M3 | event_w | 834 | 0.796 | 5.29 | 5.01 | 0.657 | 0.546 | 0.42 | 0.329 |
| M3 | no_w | 834 | 0.796 | 5.29 | 5.01 | 0.657 | 0.546 | 0.42 | 0.329 |
| M3b | event_w | 834 | 0.685 | 5 | 4.9 | 0.561 | 0.454 | 0.344 | 0.251 |
| M3b | no_w | 834 | 0.65 | 4.98 | 4.88 | 0.529 | 0.422 | 0.323 | 0.248 |
| M4 | event_w | 834 | 0.805 | 5.85 | 5.27 | 0.683 | 0.602 | 0.5 | 0.388 |
| M4 | no_w | 834 | 0.809 | 5.69 | 5.23 | 0.683 | 0.596 | 0.49 | 0.375 |

Confusion matrix of best model by overall F2 (M4, event_w), latest point:

| index | pred Safe | pred Elevated | pred Critical |
|---|---|---|---|
| true Safe | 8491 | 418 | 22 |
| true Elevated | 275 | 1708 | 176 |
| true Critical | 27 | 136 | 671 |
