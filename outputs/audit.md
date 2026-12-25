# Data audit (Phase 1)

## 1. Size

| index | rows | events | min time_to_tca | max time_to_tca | rows with time_to_tca < 2 | rows with time_to_tca < 0 |
|---|---|---|---|---|---|---|
| train | 162634 | 13154 | -0.15 | 6.99 | 50695 | 391 |
| test | 24484 | 2167 | 2 | 6.99 | 0 | 0 |

CDMs per event:

| index | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| train | 1.32e+04 | 12.4 | 7.51 | 1 | 5 | 13 | 20 | 23 |
| test | 2.17e+03 | 11.3 | 4.71 | 1 | 7 | 14 | 15 | 17 |

## 2. Training framing

- Events in train: **13154**
- Events with NO CDM at time_to_tca >= 2 (dropped): **1212**
- Events whose FINAL CDM is already at time_to_tca >= 2 (target is 'early'): **3050**
- Events with >= 1 prediction point (CDM >= 2 d, excluding the final CDM): **11924** (-> 18 more events dropped because their only CDM >= 2 d is the final one)
- Total prediction points: **108889** (mean 9.1 per event)

time_to_tca of the final CDM (train):

| index | count | mean | std | min | 5% | 25% | 50% | 75% | 95% | max |
|---|---|---|---|---|---|---|---|---|---|---|
| final ttc | 1.32e+04 | 1.22 | 1.85 | -0.15 | 0.0102 | 0.112 | 0.24 | 1.63 | 5.58 | 6.76 |

Prediction points per horizon bucket:

| bucket | points | events |
|---|---|---|
| [6-7d] | 20043 | 8426 |
| [5-6d] | 21437 | 8405 |
| [4-5d] | 21788 | 8436 |
| [3-4d] | 22468 | 8553 |
| [2-3d] | 23153 | 8717 |

## 3. Target: final-CDM risk (log10 Pc)

- Final risk == -30 floor: **8349** events (63.5%)
- Final risk >= -6 (high-risk): **365** (2.77%)
- Final risk >= -4: **13** (0.10%)

| risk | events |
|---|---|
| == -30 | 8349 |
| (-30,-10] | 2417 |
| (-10,-8] | 773 |
| (-8,-6] | 1250 |
| (-6,-5] | 290 |
| (-5,-4] | 62 |
| (-4,-3] | 11 |
| > -3 | 2 |

Note: bins are right-closed, so `(-6,-5]` excludes exactly -6 and `(-5,-4]` contains -4.

## 4. Final-tier distribution (train, all events)

| index | events | share |
|---|---|---|
| Safe | 9843 | 0.748 |
| Elevated | 2403 | 0.183 |
| Critical | 908 | 0.069 |

Why events are Critical:

- via risk >= -4 only: **3**
- via miss_distance < 1000 m only: **895**
- via both: **10**

Final tier for the 11924 events kept for modelling:

| index | events | share |
|---|---|---|
| Safe | 8931 | 0.749 |
| Elevated | 2159 | 0.181 |
| Critical | 834 | 0.0699 |

Tier of the latest available CDM (>= 2 d) - train vs test (shift check):

| index | train latest>=2d | test latest |
|---|---|---|
| Safe | 0.741 | 0.683 |
| Elevated | 0.188 | 0.231 |
| Critical | 0.071 | 0.0858 |

## 5. Missing values

| index | train NaN | train % | test NaN | test % |
|---|---|---|---|---|
| c_sigma_r | 11 | 0.00676 | 6 | 0.0245 |
| F10 | 6822 | 4.19 | 1329 | 5.43 |
| AP | 6822 | 4.19 | 1329 | 5.43 |

- F10 and AP missing together in the same rows: **True**; affects 507 events (all CDMs of the event missing in 475 of them)

c_object_type values:

| c_object_type | train | test |
|---|---|---|
| DEBRIS | 94470 | 14942 |
| UNKNOWN | 50542 | 7112 |
| PAYLOAD | 15498 | 2090 |
| ROCKET BODY | 1947 | 311 |
| TBA | 177 | 29 |

## 6. Outliers

| column | n >= 1e+07 | distinct sentinel values | events affected | p50 (clean) | p99 (clean) | max (clean) | test n sentinel |
|---|---|---|---|---|---|---|---|
| c_sigma_r | 2652 | 1 | 586 | 66.3 | 3.97e+03 | 9.84e+05 | 291 |
| t_sigma_r | 2486 | 1 | 732 | 4.7 | 33.5 | 2.77e+03 | 370 |

Sentinel value ~6.378e7 m (= 10 x Earth radius) is physically meaningless for a position uncertainty -> will be set to NaN with an indicator flag in feature engineering.

Other numeric columns (train):

| index | count | mean | std | min | 1% | 50% | 99% | max |
|---|---|---|---|---|---|---|---|---|
| miss_distance | 1.63e+05 | 1.65e+04 | 1.43e+04 | 9 | 256 | 1.24e+04 | 5.54e+04 | 6.74e+04 |
| relative_speed | 1.63e+05 | 1.07e+04 | 4.34e+03 | 4 | 199 | 1.23e+04 | 1.52e+04 | 1.71e+04 |
| max_risk_estimate | 1.63e+05 | -6.28 | 1.01 | -9.81 | -8.41 | -6.33 | -3.73 | -1.08 |
| F10 | 1.56e+05 | 78.1 | 14.7 | 66 | 66 | 72 | 135 | 246 |
| AP | 1.56e+05 | 8.61 | 8.45 | 0 | 1 | 6 | 44 | 108 |

max_risk_estimate where risk == -30 (train rows):

| index | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| max_risk_estimate | 6.72e+04 | -6.49 | 0.951 | -9.75 | -7.16 | -6.53 | -5.85 | -2.42 |

## 7. Test conditions

- Smallest time_to_tca in test: **2.000** (all >= 2: True)
- Test contains a `risk` column for its (>= 2 d) CDMs; the final-CDM target is NOT in test.
