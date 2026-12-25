# Leakage audit

## Mode: past_risk_OFF

### 1. Point-by-point audit (3 random events)

Each feature row is compared with a naive reference that explicitly keeps only CDMs with time_to_tca >= the point's time_to_tca (`ttc_used_min` must equal `time_to_tca`). Checked features: n_cdms_seen, time_since_first, and latest/delta/min/max/mean/std/slope of log_md, max_risk_estimate.

Event 8538 (21 CDMs, 15 prediction points):

| time_to_tca | ttc_used_max | ttc_used_min | n_cdms_seen | log_md | log_md_min | log_md_mean | log_md_slope | mre_slope | n_features_checked | match_reference |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.796 | 6.796 | 6.796 | 1 | 4.314 | 4.314 | 4.314 | NaN | NaN | 16 | True |
| 6.471 | 6.796 | 6.471 | 2 | 4.316 | 4.314 | 4.315 | -0.006328 | -0.001229 | 16 | True |
| 6.005 | 6.796 | 6.005 | 3 | 4.313 | 4.313 | 4.314 | 0.001813 | -0.009404 | 16 | True |
| 5.807 | 6.796 | 5.807 | 4 | 4.309 | 4.309 | 4.313 | 0.004952 | -0.01152 | 16 | True |
| 5.388 | 6.796 | 5.388 | 5 | 4.31 | 4.309 | 4.312 | 0.004439 | -0.00846 | 16 | True |
| 5.064 | 6.796 | 5.064 | 6 | 4.311 | 4.309 | 4.312 | 0.003209 | -0.005214 | 16 | True |
| 4.744 | 6.796 | 4.744 | 7 | 4.311 | 4.309 | 4.312 | 0.002342 | -0.003278 | 16 | True |
| 4.409 | 6.796 | 4.409 | 8 | 4.311 | 4.309 | 4.312 | 0.001876 | -0.001221 | 16 | True |
| 4.066 | 6.796 | 4.066 | 9 | 4.309 | 4.309 | 4.312 | 0.001872 | -0.0004669 | 16 | True |
| 3.738 | 6.796 | 3.738 | 10 | 4.312 | 4.309 | 4.312 | 0.00128 | 0.0006452 | 16 | True |
| 3.367 | 6.796 | 3.367 | 11 | 4.309 | 4.309 | 4.311 | 0.001369 | 0.0007468 | 16 | True |
| 3.053 | 6.796 | 3.053 | 12 | 4.31 | 4.309 | 4.311 | 0.001226 | 0.000868 | 16 | True |
| 2.766 | 6.796 | 2.766 | 13 | 4.309 | 4.309 | 4.311 | 0.001219 | 0.001031 | 16 | True |
| 2.468 | 6.796 | 2.468 | 14 | 4.308 | 4.308 | 4.311 | 0.001221 | 0.001043 | 16 | True |
| 2.099 | 6.796 | 2.099 | 15 | 4.309 | 4.308 | 4.311 | 0.001118 | 0.0009936 | 16 | True |

Event 1184 (21 CDMs, 15 prediction points):

| time_to_tca | ttc_used_max | ttc_used_min | n_cdms_seen | log_md | log_md_min | log_md_mean | log_md_slope | mre_slope | n_features_checked | match_reference |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.913 | 6.913 | 6.913 | 1 | 4.011 | 4.011 | 4.011 | NaN | NaN | 16 | True |
| 6.428 | 6.913 | 6.428 | 2 | 4.038 | 4.011 | 4.024 | -0.05457 | 0.06358 | 16 | True |
| 6.237 | 6.913 | 6.237 | 3 | 4.027 | 4.011 | 4.025 | -0.02929 | 0.04773 | 16 | True |
| 5.89 | 6.913 | 5.89 | 4 | 4.022 | 4.011 | 4.024 | -0.01026 | 0.03055 | 16 | True |
| 5.574 | 6.913 | 5.574 | 5 | 4.045 | 4.011 | 4.028 | -0.01775 | 0.04385 | 16 | True |
| 5.219 | 6.913 | 5.219 | 6 | 4.002 | 4.002 | 4.024 | 0.00165 | 0.03123 | 16 | True |
| 4.915 | 6.913 | 4.915 | 7 | 4.024 | 4.002 | 4.024 | 0.001041 | 0.06185 | 16 | True |
| 4.493 | 6.913 | 4.493 | 8 | 4.036 | 4.002 | 4.025 | -0.002454 | 0.07788 | 16 | True |
| 4.193 | 6.913 | 4.193 | 9 | 4.065 | 4.002 | 4.03 | -0.009609 | 0.09804 | 16 | True |
| 3.854 | 6.913 | 3.854 | 10 | 4.067 | 4.002 | 4.034 | -0.01312 | 0.102 | 16 | True |
| 3.515 | 6.913 | 3.515 | 11 | 4.076 | 4.002 | 4.037 | -0.01559 | 0.09629 | 16 | True |
| 3.206 | 6.913 | 3.206 | 12 | 4.08 | 4.002 | 4.041 | -0.01686 | 0.09217 | 16 | True |
| 2.863 | 6.913 | 2.863 | 13 | 4.081 | 4.002 | 4.044 | -0.01717 | 0.1067 | 16 | True |
| 2.512 | 6.913 | 2.512 | 14 | 4.078 | 4.002 | 4.046 | -0.01662 | 0.1116 | 16 | True |
| 2.228 | 6.913 | 2.228 | 15 | 4.079 | 4.002 | 4.049 | -0.01601 | 0.1237 | 16 | True |

Event 10146 (20 CDMs, 14 prediction points):

| time_to_tca | ttc_used_max | ttc_used_min | n_cdms_seen | log_md | log_md_min | log_md_mean | log_md_slope | mre_slope | n_features_checked | match_reference |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.788 | 6.788 | 6.788 | 1 | 3.809 | 3.809 | 3.809 | NaN | NaN | 16 | True |
| 6.433 | 6.788 | 6.433 | 2 | 3.81 | 3.809 | 3.81 | -0.002083 | -0.003753 | 16 | True |
| 6.151 | 6.788 | 6.151 | 3 | 3.729 | 3.729 | 3.783 | 0.1211 | -0.5087 | 16 | True |
| 5.801 | 6.788 | 5.801 | 4 | 3.737 | 3.729 | 3.771 | 0.08974 | -0.4032 | 16 | True |
| 5.439 | 6.788 | 5.439 | 5 | 3.774 | 3.729 | 3.772 | 0.04078 | -0.2902 | 16 | True |
| 5.09 | 6.788 | 5.09 | 6 | 3.781 | 3.729 | 3.773 | 0.01863 | -0.2139 | 16 | True |
| 4.804 | 6.788 | 4.804 | 7 | 3.767 | 3.729 | 3.773 | 0.01394 | -0.1705 | 16 | True |
| 4.178 | 6.788 | 4.178 | 8 | 3.79 | 3.729 | 3.775 | 0.003541 | -0.2437 | 16 | True |
| 3.794 | 6.788 | 3.794 | 9 | 3.786 | 3.729 | 3.776 | 5.584e-05 | -0.2546 | 16 | True |
| 3.478 | 6.788 | 3.478 | 10 | 3.786 | 3.729 | 3.777 | -0.001414 | -0.21 | 16 | True |
| 3.152 | 6.788 | 3.152 | 11 | 3.791 | 3.729 | 3.778 | -0.002806 | -0.1773 | 16 | True |
| 2.802 | 6.788 | 2.802 | 12 | 3.791 | 3.729 | 3.779 | -0.003436 | -0.1521 | 16 | True |
| 2.445 | 6.788 | 2.445 | 13 | 3.754 | 3.729 | 3.777 | -0.000456 | -0.1494 | 16 | True |
| 2.112 | 6.788 | 2.112 | 14 | 3.741 | 3.729 | 3.775 | 0.002402 | -0.1507 | 16 | True |

**Result: PASS**

### 2. Final CDM never used

- Target/final columns among feature names: none
- Final CDM's risk and miss_distance overwritten with random values for every event: features at all 108889 prediction points identical = **True**
- Sanity: the overwrite does change features on the final rows themselves (100.0% changed)
**Result: PASS**

### 3. Shuffle test

CDM contents permuted within each event (time_to_tca kept in decreasing order). Share of prediction points whose feature changed:

| index | share_changed |
|---|---|
| log_md | 0.924 |
| log_md_delta | 0.884 |
| log_md_mean | 0.973 |
| log_md_slope | 0.888 |
| max_risk_estimate_slope | 0.888 |
| log_md_change_total | 0.884 |

- Unsorted input rejected by build_features: **True**
**Result: PASS**

### 4. Truncation test

All CDMs after 294 random points deleted; features at those points identical: **True**
**Result: PASS**

## Mode: past_risk_ON

### 1. Point-by-point audit (3 random events)

Each feature row is compared with a naive reference that explicitly keeps only CDMs with time_to_tca >= the point's time_to_tca (`ttc_used_min` must equal `time_to_tca`). Checked features: n_cdms_seen, time_since_first, and latest/delta/min/max/mean/std/slope of log_md, max_risk_estimate, risk_clip.

Event 8538 (21 CDMs, 15 prediction points):

| time_to_tca | ttc_used_max | ttc_used_min | n_cdms_seen | log_md | log_md_min | log_md_mean | log_md_slope | mre_slope | n_features_checked | match_reference |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.796 | 6.796 | 6.796 | 1 | 4.314 | 4.314 | 4.314 | NaN | NaN | 23 | True |
| 6.471 | 6.796 | 6.471 | 2 | 4.316 | 4.314 | 4.315 | -0.006328 | -0.001229 | 23 | True |
| 6.005 | 6.796 | 6.005 | 3 | 4.313 | 4.313 | 4.314 | 0.001813 | -0.009404 | 23 | True |
| 5.807 | 6.796 | 5.807 | 4 | 4.309 | 4.309 | 4.313 | 0.004952 | -0.01152 | 23 | True |
| 5.388 | 6.796 | 5.388 | 5 | 4.31 | 4.309 | 4.312 | 0.004439 | -0.00846 | 23 | True |
| 5.064 | 6.796 | 5.064 | 6 | 4.311 | 4.309 | 4.312 | 0.003209 | -0.005214 | 23 | True |
| 4.744 | 6.796 | 4.744 | 7 | 4.311 | 4.309 | 4.312 | 0.002342 | -0.003278 | 23 | True |
| 4.409 | 6.796 | 4.409 | 8 | 4.311 | 4.309 | 4.312 | 0.001876 | -0.001221 | 23 | True |
| 4.066 | 6.796 | 4.066 | 9 | 4.309 | 4.309 | 4.312 | 0.001872 | -0.0004669 | 23 | True |
| 3.738 | 6.796 | 3.738 | 10 | 4.312 | 4.309 | 4.312 | 0.00128 | 0.0006452 | 23 | True |
| 3.367 | 6.796 | 3.367 | 11 | 4.309 | 4.309 | 4.311 | 0.001369 | 0.0007468 | 23 | True |
| 3.053 | 6.796 | 3.053 | 12 | 4.31 | 4.309 | 4.311 | 0.001226 | 0.000868 | 23 | True |
| 2.766 | 6.796 | 2.766 | 13 | 4.309 | 4.309 | 4.311 | 0.001219 | 0.001031 | 23 | True |
| 2.468 | 6.796 | 2.468 | 14 | 4.308 | 4.308 | 4.311 | 0.001221 | 0.001043 | 23 | True |
| 2.099 | 6.796 | 2.099 | 15 | 4.309 | 4.308 | 4.311 | 0.001118 | 0.0009936 | 23 | True |

Event 1184 (21 CDMs, 15 prediction points):

| time_to_tca | ttc_used_max | ttc_used_min | n_cdms_seen | log_md | log_md_min | log_md_mean | log_md_slope | mre_slope | n_features_checked | match_reference |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.913 | 6.913 | 6.913 | 1 | 4.011 | 4.011 | 4.011 | NaN | NaN | 23 | True |
| 6.428 | 6.913 | 6.428 | 2 | 4.038 | 4.011 | 4.024 | -0.05457 | 0.06358 | 23 | True |
| 6.237 | 6.913 | 6.237 | 3 | 4.027 | 4.011 | 4.025 | -0.02929 | 0.04773 | 23 | True |
| 5.89 | 6.913 | 5.89 | 4 | 4.022 | 4.011 | 4.024 | -0.01026 | 0.03055 | 23 | True |
| 5.574 | 6.913 | 5.574 | 5 | 4.045 | 4.011 | 4.028 | -0.01775 | 0.04385 | 23 | True |
| 5.219 | 6.913 | 5.219 | 6 | 4.002 | 4.002 | 4.024 | 0.00165 | 0.03123 | 23 | True |
| 4.915 | 6.913 | 4.915 | 7 | 4.024 | 4.002 | 4.024 | 0.001041 | 0.06185 | 23 | True |
| 4.493 | 6.913 | 4.493 | 8 | 4.036 | 4.002 | 4.025 | -0.002454 | 0.07788 | 23 | True |
| 4.193 | 6.913 | 4.193 | 9 | 4.065 | 4.002 | 4.03 | -0.009609 | 0.09804 | 23 | True |
| 3.854 | 6.913 | 3.854 | 10 | 4.067 | 4.002 | 4.034 | -0.01312 | 0.102 | 23 | True |
| 3.515 | 6.913 | 3.515 | 11 | 4.076 | 4.002 | 4.037 | -0.01559 | 0.09629 | 23 | True |
| 3.206 | 6.913 | 3.206 | 12 | 4.08 | 4.002 | 4.041 | -0.01686 | 0.09217 | 23 | True |
| 2.863 | 6.913 | 2.863 | 13 | 4.081 | 4.002 | 4.044 | -0.01717 | 0.1067 | 23 | True |
| 2.512 | 6.913 | 2.512 | 14 | 4.078 | 4.002 | 4.046 | -0.01662 | 0.1116 | 23 | True |
| 2.228 | 6.913 | 2.228 | 15 | 4.079 | 4.002 | 4.049 | -0.01601 | 0.1237 | 23 | True |

Event 10146 (20 CDMs, 14 prediction points):

| time_to_tca | ttc_used_max | ttc_used_min | n_cdms_seen | log_md | log_md_min | log_md_mean | log_md_slope | mre_slope | n_features_checked | match_reference |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.788 | 6.788 | 6.788 | 1 | 3.809 | 3.809 | 3.809 | NaN | NaN | 23 | True |
| 6.433 | 6.788 | 6.433 | 2 | 3.81 | 3.809 | 3.81 | -0.002083 | -0.003753 | 23 | True |
| 6.151 | 6.788 | 6.151 | 3 | 3.729 | 3.729 | 3.783 | 0.1211 | -0.5087 | 23 | True |
| 5.801 | 6.788 | 5.801 | 4 | 3.737 | 3.729 | 3.771 | 0.08974 | -0.4032 | 23 | True |
| 5.439 | 6.788 | 5.439 | 5 | 3.774 | 3.729 | 3.772 | 0.04078 | -0.2902 | 23 | True |
| 5.09 | 6.788 | 5.09 | 6 | 3.781 | 3.729 | 3.773 | 0.01863 | -0.2139 | 23 | True |
| 4.804 | 6.788 | 4.804 | 7 | 3.767 | 3.729 | 3.773 | 0.01394 | -0.1705 | 23 | True |
| 4.178 | 6.788 | 4.178 | 8 | 3.79 | 3.729 | 3.775 | 0.003541 | -0.2437 | 23 | True |
| 3.794 | 6.788 | 3.794 | 9 | 3.786 | 3.729 | 3.776 | 5.584e-05 | -0.2546 | 23 | True |
| 3.478 | 6.788 | 3.478 | 10 | 3.786 | 3.729 | 3.777 | -0.001414 | -0.21 | 23 | True |
| 3.152 | 6.788 | 3.152 | 11 | 3.791 | 3.729 | 3.778 | -0.002806 | -0.1773 | 23 | True |
| 2.802 | 6.788 | 2.802 | 12 | 3.791 | 3.729 | 3.779 | -0.003436 | -0.1521 | 23 | True |
| 2.445 | 6.788 | 2.445 | 13 | 3.754 | 3.729 | 3.777 | -0.000456 | -0.1494 | 23 | True |
| 2.112 | 6.788 | 2.112 | 14 | 3.741 | 3.729 | 3.775 | 0.002402 | -0.1507 | 23 | True |

**Result: PASS**

### 2. Final CDM never used

- Target/final columns among feature names: none
- Final CDM's risk and miss_distance overwritten with random values for every event: features at all 108889 prediction points identical = **True**
- Sanity: the overwrite does change features on the final rows themselves (100.0% changed)
**Result: PASS**

### 3. Shuffle test

CDM contents permuted within each event (time_to_tca kept in decreasing order). Share of prediction points whose feature changed:

| index | share_changed |
|---|---|
| log_md | 0.924 |
| log_md_delta | 0.884 |
| log_md_mean | 0.973 |
| log_md_slope | 0.888 |
| max_risk_estimate_slope | 0.888 |
| log_md_change_total | 0.884 |

- Unsorted input rejected by build_features: **True**
**Result: PASS**

### 4. Truncation test

All CDMs after 294 random points deleted; features at those points identical: **True**
**Result: PASS**

## Overall: PASS
