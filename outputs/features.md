# Features (Phase 3)

## past_risk_OFF: 59 features

`time_to_tca`, `miss_distance`, `relative_speed`, `relative_position_r`, `relative_position_t`, `relative_position_n`, `c_sigma_r`, `t_sigma_r`, `max_risk_estimate`, `F10`, `AP`, `c_sigma_r_sentinel`, `t_sigma_r_sentinel`, `c_sigma_r_missing`, `c_object_type`, `log_md`, `sigma_comb`, `log_sigma_comb`, `md_over_sigma`, `pos_r_norm`, `pos_t_norm`, `pos_n_norm`, `log_pc_2d`, `log_md_over_1km`, `log_md_over_5km`, `n_cdms_seen`, `time_since_first`, `log_md_delta`, `log_md_change_total`, `log_md_min`, `log_md_max`, `log_md_mean`, `log_md_std`, `log_md_slope`, `log_md_at_tca`, `max_risk_estimate_delta`, `max_risk_estimate_change_total`, `max_risk_estimate_min`, `max_risk_estimate_max`, `max_risk_estimate_mean`, `max_risk_estimate_std`, `max_risk_estimate_slope`, `max_risk_estimate_at_tca`, `log_sigma_comb_delta`, `log_sigma_comb_change_total`, `log_sigma_comb_min`, `log_sigma_comb_max`, `log_sigma_comb_mean`, `log_sigma_comb_std`, `log_sigma_comb_slope`, `log_sigma_comb_at_tca`, `log_pc_2d_delta`, `log_pc_2d_change_total`, `log_pc_2d_min`, `log_pc_2d_max`, `log_pc_2d_mean`, `log_pc_2d_std`, `log_pc_2d_slope`, `log_pc_2d_at_tca`

Features with NaNs (left as NaN for LightGBM/CatBoost):

| index | train NaN % | test NaN % |
|---|---|---|
| c_sigma_r | 1.64 | 1.21 |
| t_sigma_r | 1.53 | 1.51 |
| F10 | 4.19 | 5.43 |
| AP | 4.19 | 5.43 |
| sigma_comb | 3.16 | 2.72 |
| log_sigma_comb | 3.16 | 2.72 |
| md_over_sigma | 3.16 | 2.72 |
| log_pc_2d | 3.16 | 2.72 |
| log_md_delta | 8.09 | 8.85 |
| log_md_std | 8.09 | 8.85 |
| log_md_slope | 8.09 | 8.85 |
| log_md_at_tca | 8.09 | 8.85 |
| max_risk_estimate_delta | 8.09 | 8.85 |
| max_risk_estimate_std | 8.09 | 8.85 |
| max_risk_estimate_slope | 8.09 | 8.85 |
| max_risk_estimate_at_tca | 8.09 | 8.85 |
| log_sigma_comb_delta | 11.4 | 11.7 |
| log_sigma_comb_change_total | 3.16 | 2.72 |
| log_sigma_comb_min | 2.08 | 1.74 |
| log_sigma_comb_max | 2.08 | 1.74 |
| log_sigma_comb_mean | 2.08 | 1.74 |
| log_sigma_comb_std | 10.4 | 10.7 |
| log_sigma_comb_slope | 10.4 | 10.7 |
| log_sigma_comb_at_tca | 10.4 | 10.7 |
| log_pc_2d_delta | 11.4 | 11.7 |
| log_pc_2d_change_total | 3.16 | 2.72 |
| log_pc_2d_min | 2.08 | 1.74 |
| log_pc_2d_max | 2.08 | 1.74 |
| log_pc_2d_mean | 2.08 | 1.74 |
| log_pc_2d_std | 10.4 | 10.7 |
| log_pc_2d_slope | 10.4 | 10.7 |
| log_pc_2d_at_tca | 10.4 | 10.7 |

## past_risk_ON: 70 features

`time_to_tca`, `miss_distance`, `relative_speed`, `relative_position_r`, `relative_position_t`, `relative_position_n`, `c_sigma_r`, `t_sigma_r`, `max_risk_estimate`, `F10`, `AP`, `c_sigma_r_sentinel`, `t_sigma_r_sentinel`, `c_sigma_r_missing`, `c_object_type`, `log_md`, `sigma_comb`, `log_sigma_comb`, `md_over_sigma`, `pos_r_norm`, `pos_t_norm`, `pos_n_norm`, `log_pc_2d`, `log_md_over_1km`, `log_md_over_5km`, `risk_clip`, `risk_is_floor`, `n_cdms_seen`, `time_since_first`, `log_md_delta`, `log_md_change_total`, `log_md_min`, `log_md_max`, `log_md_mean`, `log_md_std`, `log_md_slope`, `log_md_at_tca`, `max_risk_estimate_delta`, `max_risk_estimate_change_total`, `max_risk_estimate_min`, `max_risk_estimate_max`, `max_risk_estimate_mean`, `max_risk_estimate_std`, `max_risk_estimate_slope`, `max_risk_estimate_at_tca`, `log_sigma_comb_delta`, `log_sigma_comb_change_total`, `log_sigma_comb_min`, `log_sigma_comb_max`, `log_sigma_comb_mean`, `log_sigma_comb_std`, `log_sigma_comb_slope`, `log_sigma_comb_at_tca`, `log_pc_2d_delta`, `log_pc_2d_change_total`, `log_pc_2d_min`, `log_pc_2d_max`, `log_pc_2d_mean`, `log_pc_2d_std`, `log_pc_2d_slope`, `log_pc_2d_at_tca`, `risk_clip_delta`, `risk_clip_change_total`, `risk_clip_min`, `risk_clip_max`, `risk_clip_mean`, `risk_clip_std`, `risk_clip_slope`, `risk_clip_at_tca`, `risk_floor_share`

Features with NaNs (left as NaN for LightGBM/CatBoost):

| index | train NaN % | test NaN % |
|---|---|---|
| c_sigma_r | 1.64 | 1.21 |
| t_sigma_r | 1.53 | 1.51 |
| F10 | 4.19 | 5.43 |
| AP | 4.19 | 5.43 |
| sigma_comb | 3.16 | 2.72 |
| log_sigma_comb | 3.16 | 2.72 |
| md_over_sigma | 3.16 | 2.72 |
| log_pc_2d | 3.16 | 2.72 |
| log_md_delta | 8.09 | 8.85 |
| log_md_std | 8.09 | 8.85 |
| log_md_slope | 8.09 | 8.85 |
| log_md_at_tca | 8.09 | 8.85 |
| max_risk_estimate_delta | 8.09 | 8.85 |
| max_risk_estimate_std | 8.09 | 8.85 |
| max_risk_estimate_slope | 8.09 | 8.85 |
| max_risk_estimate_at_tca | 8.09 | 8.85 |
| log_sigma_comb_delta | 11.4 | 11.7 |
| log_sigma_comb_change_total | 3.16 | 2.72 |
| log_sigma_comb_min | 2.08 | 1.74 |
| log_sigma_comb_max | 2.08 | 1.74 |
| log_sigma_comb_mean | 2.08 | 1.74 |
| log_sigma_comb_std | 10.4 | 10.7 |
| log_sigma_comb_slope | 10.4 | 10.7 |
| log_sigma_comb_at_tca | 10.4 | 10.7 |
| log_pc_2d_delta | 11.4 | 11.7 |
| log_pc_2d_change_total | 3.16 | 2.72 |
| log_pc_2d_min | 2.08 | 1.74 |
| log_pc_2d_max | 2.08 | 1.74 |
| log_pc_2d_mean | 2.08 | 1.74 |
| log_pc_2d_std | 10.4 | 10.7 |
| log_pc_2d_slope | 10.4 | 10.7 |
| log_pc_2d_at_tca | 10.4 | 10.7 |
| risk_clip_delta | 8.09 | 8.85 |
| risk_clip_std | 8.09 | 8.85 |
| risk_clip_slope | 8.09 | 8.85 |
| risk_clip_at_tca | 8.09 | 8.85 |
