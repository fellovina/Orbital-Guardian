# Baselines (Phase 2)

Evaluated on every prediction point (CDM with time_to_tca >= 2 d, excluding the final CDM). `latest` = the latest available point per event (exactly the test scenario).

Confusion matrix, past_risk_OFF B2_rule_latest, latest point:

| index | pred Safe | pred Elevated | pred Critical |
|---|---|---|---|
| true Safe | 8619 | 280 | 32 |
| true Elevated | 391 | 1617 | 151 |
| true Critical | 27 | 143 | 664 |

Confusion matrix, past_risk_ON B2_rule_latest, latest point:

| index | pred Safe | pred Elevated | pred Critical |
|---|---|---|---|
| true Safe | 8492 | 405 | 34 |
| true Elevated | 241 | 1763 | 155 |
| true Critical | 25 | 144 | 665 |

## Overall and latest point

| mode | model | horizon | F2_critical | recall_Critical | precision_Critical | recall_Elevated | recall_Safe | macro_F1 | MAE_risk | MAE_risk_high | MAE_log_md |
|---|---|---|---|---|---|---|---|---|---|---|---|
| past_risk_OFF | B1_persistence | overall | 0.686 | 0.707 | 0.614 | 0.759 | 0.667 | 0.647 | 3.51 | 0.538 | 0.138 |
| past_risk_OFF | B1_persistence | latest | 0.791 | 0.805 | 0.739 | 0.818 | 0.722 | 0.713 | 3.16 | 0.518 | 0.0962 |
| past_risk_OFF | B2_rule_latest | overall | 0.691 | 0.694 | 0.678 | 0.706 | 0.943 | 0.781 | NaN | NaN | 0.138 |
| past_risk_OFF | B2_rule_latest | latest | 0.794 | 0.796 | 0.784 | 0.749 | 0.965 | 0.84 | NaN | NaN | 0.0962 |
| past_risk_ON | B1_persistence | overall | 0.691 | 0.7 | 0.657 | 0.742 | 0.91 | 0.768 | 0.801 | 0.625 | 0.138 |
| past_risk_ON | B1_persistence | latest | 0.794 | 0.797 | 0.779 | 0.817 | 0.951 | 0.846 | 0.359 | 0.57 | 0.0962 |
| past_risk_ON | B2_rule_latest | overall | 0.691 | 0.7 | 0.657 | 0.742 | 0.91 | 0.768 | NaN | NaN | 0.138 |
| past_risk_ON | B2_rule_latest | latest | 0.794 | 0.797 | 0.779 | 0.817 | 0.951 | 0.846 | NaN | NaN | 0.0962 |

## By horizon bucket

| mode | model | horizon | F2_critical | recall_Critical | precision_Critical | recall_Elevated | recall_Safe | macro_F1 | MAE_risk | MAE_risk_high | MAE_log_md |
|---|---|---|---|---|---|---|---|---|---|---|---|
| past_risk_OFF | B1_persistence | [6-7d] | 0.578 | 0.594 | 0.522 | 0.69 | 0.642 | 0.587 | 3.39 | 0.506 | 0.198 |
| past_risk_OFF | B1_persistence | [5-6d] | 0.627 | 0.645 | 0.565 | 0.718 | 0.651 | 0.612 | 3.45 | 0.536 | 0.173 |
| past_risk_OFF | B1_persistence | [4-5d] | 0.686 | 0.711 | 0.602 | 0.751 | 0.662 | 0.643 | 3.53 | 0.59 | 0.143 |
| past_risk_OFF | B1_persistence | [3-4d] | 0.727 | 0.753 | 0.639 | 0.783 | 0.673 | 0.666 | 3.56 | 0.49 | 0.111 |
| past_risk_OFF | B1_persistence | [2-3d] | 0.796 | 0.816 | 0.724 | 0.838 | 0.702 | 0.715 | 3.58 | 0.572 | 0.0769 |
| past_risk_OFF | B2_rule_latest | [6-7d] | 0.579 | 0.58 | 0.577 | 0.593 | 0.918 | 0.698 | NaN | NaN | 0.198 |
| past_risk_OFF | B2_rule_latest | [5-6d] | 0.628 | 0.63 | 0.623 | 0.644 | 0.928 | 0.735 | NaN | NaN | 0.173 |
| past_risk_OFF | B2_rule_latest | [4-5d] | 0.689 | 0.696 | 0.661 | 0.692 | 0.942 | 0.774 | NaN | NaN | 0.143 |
| past_risk_OFF | B2_rule_latest | [3-4d] | 0.737 | 0.743 | 0.713 | 0.754 | 0.955 | 0.815 | NaN | NaN | 0.111 |
| past_risk_OFF | B2_rule_latest | [2-3d] | 0.804 | 0.806 | 0.798 | 0.826 | 0.969 | 0.867 | NaN | NaN | 0.0769 |
| past_risk_ON | B1_persistence | [6-7d] | 0.582 | 0.589 | 0.553 | 0.65 | 0.862 | 0.682 | 1.19 | 0.623 | 0.198 |
| past_risk_ON | B1_persistence | [5-6d] | 0.63 | 0.638 | 0.601 | 0.69 | 0.882 | 0.719 | 1.04 | 0.655 | 0.173 |
| past_risk_ON | B1_persistence | [4-5d] | 0.688 | 0.701 | 0.641 | 0.729 | 0.908 | 0.762 | 0.844 | 0.63 | 0.143 |
| past_risk_ON | B1_persistence | [3-4d] | 0.735 | 0.746 | 0.692 | 0.778 | 0.933 | 0.805 | 0.611 | 0.555 | 0.111 |
| past_risk_ON | B1_persistence | [2-3d] | 0.803 | 0.807 | 0.786 | 0.846 | 0.957 | 0.862 | 0.385 | 0.648 | 0.0769 |
| past_risk_ON | B2_rule_latest | [6-7d] | 0.582 | 0.589 | 0.553 | 0.65 | 0.862 | 0.682 | NaN | NaN | 0.198 |
| past_risk_ON | B2_rule_latest | [5-6d] | 0.63 | 0.638 | 0.601 | 0.69 | 0.882 | 0.719 | NaN | NaN | 0.173 |
| past_risk_ON | B2_rule_latest | [4-5d] | 0.688 | 0.701 | 0.641 | 0.729 | 0.908 | 0.762 | NaN | NaN | 0.143 |
| past_risk_ON | B2_rule_latest | [3-4d] | 0.735 | 0.746 | 0.692 | 0.778 | 0.933 | 0.805 | NaN | NaN | 0.111 |
| past_risk_ON | B2_rule_latest | [2-3d] | 0.803 | 0.807 | 0.786 | 0.846 | 0.957 | 0.862 | NaN | NaN | 0.0769 |

## First-warning lead time (true final tier = Critical)

median/mean computed over warned events; `warned_lead>=Xd` over all Critical events.

| mode | model | critical_events | warned_at_latest_point | median_lead_days | mean_lead_days | warned_lead>=3d | warned_lead>=4d | warned_lead>=5d | warned_lead>=6d |
|---|---|---|---|---|---|---|---|---|---|
| past_risk_OFF | B1_persistence | 834 | 0.805 | 5.35 | 5.03 | 0.663 | 0.559 | 0.433 | 0.338 |
| past_risk_OFF | B2_rule_latest | 834 | 0.796 | 5.29 | 5.01 | 0.657 | 0.546 | 0.42 | 0.329 |
| past_risk_ON | B1_persistence | 834 | 0.797 | 5.31 | 5.02 | 0.659 | 0.55 | 0.423 | 0.332 |
| past_risk_ON | B2_rule_latest | 834 | 0.797 | 5.31 | 5.02 | 0.659 | 0.55 | 0.423 | 0.332 |

Notes:

- With USE_PAST_RISK on, B1 and B2 give identical tiers (clipping at -10 does not move a tier boundary).
- Persistence never changes the miss distance, so it never crosses the 1 km / 5 km boundaries (cross_caught = 0 by construction); see baselines_metrics.csv for boundary columns.
