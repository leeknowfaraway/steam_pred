# P1 深度学习一期 评测报告与 P2 门禁判定

- 生成: 2026-10-08 00:30
- 判定: **no_go**（不满足门禁, P1到此为止, 结论落盘）
- 胜者家族: gru_h192_w120 | DLinear对照: dlinear_w120

## 门禁四条

### C1 温度目标各视野 RMSE ≤ LGBM×1.05

| 目标 | 视野 | LGBM交付 | DL(胜者族均值) | 1.05线 | 过 |
|---|---|---|---|---|---|
| main_steam_temp | h3 | 0.816 | 1.000 | 0.857 | ❌ |
| main_steam_temp | h5 | 0.993 | 1.218 | 1.043 | ❌ |
| main_steam_temp | h10 | 1.252 | 1.383 | 1.315 | ❌ |
| main_steam_temp | h15 | 1.295 | 1.403 | 1.360 | ❌ |
| reheat_steam_temp | h3 | 1.323 | 2.578 | 1.389 | ❌ |
| reheat_steam_temp | h5 | 2.018 | 3.035 | 2.119 | ❌ |
| reheat_steam_temp | h10 | 3.063 | 4.011 | 3.216 | ❌ |
| reheat_steam_temp | h15 | 3.865 | 4.467 | 4.059 | ❌ |

### C2 事件 recall ≥ cls 部署现状

| 目标 | cls部署口径 | DL(胜者族均值) | 过 |
|---|---|---|---|
| main | 0.00 | 0.33 | ✅ |
| reheat | 1.00 | 0.98 | ❌ |

### C3 误报 ≤5 次/天

- main: DL 2.1 次/天 ✅
- reheat: DL 1.3 次/天 ✅

### C4 DL 全面优于 DLinear(试金石)

- DL均值RMSE 2.387 vs DLinear 4.928, 逐组合胜 8/8(门槛≥6) ✅

## 家族聚合指标(mean±std, 种子间)

| fam                 | target            |   horizon |   rmse_mean |   rmse_std |   picp_mean |   width_mean |   seeds |
|:--------------------|:------------------|----------:|------------:|-----------:|------------:|-------------:|--------:|
| dlinear_w120        | main_steam_temp   |         3 |       2.408 |      0.170 |       0.885 |        9.656 |       3 |
| dlinear_w120        | main_steam_temp   |         5 |       4.036 |      1.000 |       0.748 |       16.624 |       3 |
| dlinear_w120        | main_steam_temp   |        10 |       3.157 |      0.536 |       0.856 |       12.231 |       3 |
| dlinear_w120        | main_steam_temp   |        15 |       3.747 |      0.654 |       0.902 |       13.002 |       3 |
| dlinear_w120        | reheat_steam_temp |         3 |       6.555 |      3.247 |       0.940 |       24.346 |       3 |
| dlinear_w120        | reheat_steam_temp |         5 |       5.635 |      2.057 |       0.946 |       27.039 |       3 |
| dlinear_w120        | reheat_steam_temp |        10 |       5.002 |      0.266 |       0.845 |       23.722 |       3 |
| dlinear_w120        | reheat_steam_temp |        15 |       8.882 |      0.339 |       0.908 |       27.483 |       3 |
| gru_h128_w120       | main_steam_temp   |         3 |       1.049 |    nan     |       0.742 |        2.160 |       1 |
| gru_h128_w120       | main_steam_temp   |         5 |       1.237 |    nan     |       0.678 |        2.212 |       1 |
| gru_h128_w120       | main_steam_temp   |        10 |       1.348 |    nan     |       0.682 |        2.173 |       1 |
| gru_h128_w120       | main_steam_temp   |        15 |       1.357 |    nan     |       0.802 |        3.198 |       1 |
| gru_h128_w120       | reheat_steam_temp |         3 |       2.544 |    nan     |       0.590 |        4.075 |       1 |
| gru_h128_w120       | reheat_steam_temp |         5 |       2.615 |    nan     |       0.508 |        3.789 |       1 |
| gru_h128_w120       | reheat_steam_temp |        10 |       3.847 |    nan     |       0.452 |        3.792 |       1 |
| gru_h128_w120       | reheat_steam_temp |        15 |       4.686 |    nan     |       0.579 |        5.846 |       1 |
| gru_h192_w120       | main_steam_temp   |         3 |       1.000 |      0.030 |       0.543 |        1.481 |       3 |
| gru_h192_w120       | main_steam_temp   |         5 |       1.218 |      0.034 |       0.609 |        1.732 |       3 |
| gru_h192_w120       | main_steam_temp   |        10 |       1.383 |      0.031 |       0.571 |        1.785 |       3 |
| gru_h192_w120       | main_steam_temp   |        15 |       1.403 |      0.111 |       0.674 |        2.513 |       3 |
| gru_h192_w120       | reheat_steam_temp |         3 |       2.578 |      0.263 |       0.610 |        3.562 |       3 |
| gru_h192_w120       | reheat_steam_temp |         5 |       3.035 |      0.456 |       0.589 |        4.278 |       3 |
| gru_h192_w120       | reheat_steam_temp |        10 |       4.011 |      0.271 |       0.552 |        4.749 |       3 |
| gru_h192_w120       | reheat_steam_temp |        15 |       4.467 |      0.044 |       0.613 |        6.497 |       3 |
| gru_h192_w120_d0.1  | main_steam_temp   |         3 |       0.980 |    nan     |       0.590 |        1.638 |       1 |
| gru_h192_w120_d0.1  | main_steam_temp   |         5 |       1.236 |    nan     |       0.540 |        1.441 |       1 |
| gru_h192_w120_d0.1  | main_steam_temp   |        10 |       1.369 |    nan     |       0.627 |        1.939 |       1 |
| gru_h192_w120_d0.1  | main_steam_temp   |        15 |       1.355 |    nan     |       0.739 |        2.603 |       1 |
| gru_h192_w120_d0.1  | reheat_steam_temp |         3 |       2.383 |    nan     |       0.590 |        3.281 |       1 |
| gru_h192_w120_d0.1  | reheat_steam_temp |         5 |       3.201 |    nan     |       0.608 |        4.124 |       1 |
| gru_h192_w120_d0.1  | reheat_steam_temp |        10 |       4.126 |    nan     |       0.542 |        4.513 |       1 |
| gru_h192_w120_d0.1  | reheat_steam_temp |        15 |       4.334 |    nan     |       0.690 |        7.797 |       1 |
| gru_h192_w120_ev0.1 | main_steam_temp   |         3 |       1.164 |    nan     |       0.581 |        2.046 |       1 |
| gru_h192_w120_ev0.1 | main_steam_temp   |         5 |       1.582 |    nan     |       0.570 |        1.853 |       1 |
| gru_h192_w120_ev0.1 | main_steam_temp   |        10 |       1.774 |    nan     |       0.698 |        3.149 |       1 |
| gru_h192_w120_ev0.1 | main_steam_temp   |        15 |       1.783 |    nan     |       0.582 |        3.438 |       1 |
| gru_h192_w120_ev0.1 | reheat_steam_temp |         3 |       1.774 |    nan     |       0.480 |        2.539 |       1 |
| gru_h192_w120_ev0.1 | reheat_steam_temp |         5 |       2.339 |    nan     |       0.537 |        3.474 |       1 |
| gru_h192_w120_ev0.1 | reheat_steam_temp |        10 |       3.725 |    nan     |       0.537 |        4.630 |       1 |
| gru_h192_w120_ev0.1 | reheat_steam_temp |        15 |       4.090 |    nan     |       0.693 |        7.363 |       1 |
| gru_h192_w120_ev1   | main_steam_temp   |         3 |       1.091 |    nan     |       0.566 |        1.819 |       1 |
| gru_h192_w120_ev1   | main_steam_temp   |         5 |       1.289 |    nan     |       0.503 |        1.712 |       1 |
| gru_h192_w120_ev1   | main_steam_temp   |        10 |       1.402 |    nan     |       0.587 |        2.078 |       1 |
| gru_h192_w120_ev1   | main_steam_temp   |        15 |       1.381 |    nan     |       0.729 |        2.714 |       1 |
| gru_h192_w120_ev1   | reheat_steam_temp |         3 |       2.854 |    nan     |       0.525 |        2.970 |       1 |
| gru_h192_w120_ev1   | reheat_steam_temp |         5 |       3.411 |    nan     |       0.525 |        4.009 |       1 |
| gru_h192_w120_ev1   | reheat_steam_temp |        10 |       4.021 |    nan     |       0.506 |        4.772 |       1 |
| gru_h192_w120_ev1   | reheat_steam_temp |        15 |       4.534 |    nan     |       0.565 |        6.080 |       1 |
| gru_h192_w90        | main_steam_temp   |         3 |       1.210 |    nan     |       0.771 |        2.208 |       1 |
| gru_h192_w90        | main_steam_temp   |         5 |       1.525 |    nan     |       0.711 |        2.166 |       1 |
| gru_h192_w90        | main_steam_temp   |        10 |       1.397 |    nan     |       0.673 |        1.963 |       1 |
| gru_h192_w90        | main_steam_temp   |        15 |       1.388 |    nan     |       0.767 |        2.712 |       1 |
| gru_h192_w90        | reheat_steam_temp |         3 |       2.115 |    nan     |       0.633 |        3.499 |       1 |
| gru_h192_w90        | reheat_steam_temp |         5 |       3.209 |    nan     |       0.447 |        3.087 |       1 |
| gru_h192_w90        | reheat_steam_temp |        10 |       4.123 |    nan     |       0.558 |        4.790 |       1 |
| gru_h192_w90        | reheat_steam_temp |        15 |       4.533 |    nan     |       0.666 |        7.085 |       1 |
| gru_h256_w120       | main_steam_temp   |         3 |       1.108 |    nan     |       0.510 |        1.511 |       1 |
| gru_h256_w120       | main_steam_temp   |         5 |       1.333 |    nan     |       0.392 |        1.525 |       1 |
| gru_h256_w120       | main_steam_temp   |        10 |       1.375 |    nan     |       0.694 |        2.100 |       1 |
| gru_h256_w120       | main_steam_temp   |        15 |       1.355 |    nan     |       0.591 |        2.102 |       1 |
| gru_h256_w120       | reheat_steam_temp |         3 |       2.631 |    nan     |       0.362 |        3.615 |       1 |
| gru_h256_w120       | reheat_steam_temp |         5 |       3.455 |    nan     |       0.428 |        3.862 |       1 |
| gru_h256_w120       | reheat_steam_temp |        10 |       4.308 |    nan     |       0.589 |        5.556 |       1 |
| gru_h256_w120       | reheat_steam_temp |        15 |       4.717 |    nan     |       0.614 |        6.279 |       1 |
| tcn_w120            | main_steam_temp   |         3 |       1.059 |      0.163 |       0.722 |        2.375 |       3 |
| tcn_w120            | main_steam_temp   |         5 |       1.317 |      0.127 |       0.768 |        2.830 |       3 |
| tcn_w120            | main_steam_temp   |        10 |       1.407 |      0.118 |       0.867 |        3.776 |       3 |
| tcn_w120            | main_steam_temp   |        15 |       1.427 |      0.073 |       0.900 |        4.525 |       3 |
| tcn_w120            | reheat_steam_temp |         3 |       2.653 |      0.775 |       0.660 |        5.087 |       3 |
| tcn_w120            | reheat_steam_temp |         5 |       3.092 |      0.684 |       0.723 |        6.466 |       3 |
| tcn_w120            | reheat_steam_temp |        10 |       4.388 |      0.370 |       0.737 |        8.751 |       3 |
| tcn_w120            | reheat_steam_temp |        15 |       4.983 |      0.084 |       0.795 |       10.778 |       3 |

## 事件层(逐run)

|   n_events |   recall |   lead_med |   false_day |   n_fire |   days | exp                     | fam                 | target   |   threshold | thr_how                                                                                                                               |
|-----------:|---------:|-----------:|------------:|---------:|-------:|:------------------------|:--------------------|:---------|------------:|:--------------------------------------------------------------------------------------------------------------------------------------|
|          1 |    0.000 |    nan     |       0.327 |        2 |  6.124 | gru_h192_w90_s42        | gru_h192_w90        | main     |       0.250 | calibrate_threshold标定({'recall': 0.3333333333333333, 'lead_med': 26.0, 'false_day': 2.931937172774869, 'duty': 7.283304246655033})    |
|         20 |    1.000 |    140.000 |       1.796 |       21 |  6.124 | gru_h192_w90_s42        | gru_h192_w90        | reheat   |       0.600 | calibrate_threshold标定({'recall': 0.7428571428571429, 'lead_med': 12.0, 'false_day': 5.612565445026178, 'duty': 14.636416521233276})   |
|          1 |    1.000 |   2970.000 |       2.130 |       14 |  6.103 | dlinear_w120_s10        | dlinear_w120        | main     |       0.600 | calibrate_threshold标定({'recall': 0.5, 'lead_med': 35.0, 'false_day': 5.453274295036122, 'duty': 10.924027033325565})                  |
|         20 |    0.900 |    133.500 |       3.605 |       31 |  6.103 | dlinear_w120_s10        | dlinear_w120        | reheat   |       0.800 | calibrate_threshold标定({'recall': 0.4857142857142857, 'lead_med': 26.0, 'false_day': 7.718480540666511, 'duty': 8.37800046609182})     |
|          1 |    1.000 |   4379.000 |       1.638 |       11 |  6.103 | dlinear_w120_s2026      | dlinear_w120        | main     |       0.650 | calibrate_threshold标定({'recall': 0.5, 'lead_med': 33.0, 'false_day': 2.8524819389419718, 'duty': 5.336751340013983})                  |
|         20 |    0.950 |    959.000 |       2.621 |       23 |  6.103 | dlinear_w120_s2026      | dlinear_w120        | reheat   |       0.850 | calibrate_threshold标定({'recall': 0.4857142857142857, 'lead_med': 31.0, 'false_day': 8.137963178746213, 'duty': 11.116289909112096})   |
|          1 |    1.000 |    533.000 |       3.605 |       23 |  6.103 | dlinear_w120_s42        | dlinear_w120        | main     |       0.700 | 固定档回退(recall=0.00)                                                                                                                    |
|         20 |    0.950 |    921.000 |       2.621 |       23 |  6.103 | dlinear_w120_s42        | dlinear_w120        | reheat   |       0.850 | calibrate_threshold标定({'recall': 0.37142857142857144, 'lead_med': 44.0, 'false_day': 5.453274295036122, 'duty': 7.620601258447915})   |
|          1 |    0.000 |    nan     |       5.734 |       35 |  6.103 | gru_h128_w120_s42       | gru_h128_w120       | main     |       0.150 | calibrate_threshold标定({'recall': 0.16666666666666666, 'lead_med': 29.0, 'false_day': 4.86599860172454, 'duty': 9.158704264740154})    |
|         20 |    1.000 |   1054.000 |       0.983 |       12 |  6.103 | gru_h128_w120_s42       | gru_h128_w120       | reheat   |       0.600 | calibrate_threshold标定({'recall': 0.7142857142857143, 'lead_med': 27.0, 'false_day': 5.285481239804241, 'duty': 9.805406665113027})    |
|          1 |    1.000 |    539.000 |       3.113 |       20 |  6.103 | gru_h192_w120_d0.1_s42  | gru_h192_w120_d0.1  | main     |       0.100 | calibrate_threshold标定({'recall': 0.5, 'lead_med': 30.0, 'false_day': 3.8592402703332556, 'duty': 7.4283383826613845})                 |
|         20 |    0.900 |    162.500 |       2.130 |       22 |  6.103 | gru_h192_w120_d0.1_s42  | gru_h192_w120_d0.1  | reheat   |       0.700 | calibrate_threshold标定({'recall': 0.5142857142857142, 'lead_med': 4.5, 'false_day': 3.1041715217897927, 'duty': 3.4257748776508974})   |
|          1 |    1.000 |     51.000 |       2.621 |       17 |  6.103 | gru_h192_w120_ev0.1_s42 | gru_h192_w120_ev0.1 | main     |       0.200 | calibrate_threshold标定({'recall': 0.5, 'lead_med': 33.0, 'false_day': 3.943136797949196, 'duty': 7.964343975763226})                   |
|         20 |    0.950 |    151.000 |       1.966 |       22 |  6.103 | gru_h192_w120_ev0.1_s42 | gru_h192_w120_ev0.1 | reheat   |       0.550 | calibrate_threshold标定({'recall': 0.7428571428571429, 'lead_med': 11.5, 'false_day': 6.124446515963645, 'duty': 13.866231647634583})   |
|          1 |    1.000 |      6.000 |       3.768 |       24 |  6.103 | gru_h192_w120_ev1_s42   | gru_h192_w120_ev1   | main     |       0.050 | calibrate_threshold标定({'recall': 0.5, 'lead_med': 32.0, 'false_day': 4.86599860172454, 'duty': 5.709624796084829})                    |
|         20 |    0.900 |    167.000 |       1.802 |       20 |  6.103 | gru_h192_w120_ev1_s42   | gru_h192_w120_ev1   | reheat   |       0.650 | calibrate_threshold标定({'recall': 0.5428571428571428, 'lead_med': 27.0, 'false_day': 4.614309018876718, 'duty': 11.867862969004895})   |
|          1 |    0.000 |    nan     |       3.113 |       19 |  6.103 | gru_h192_w120_s10       | gru_h192_w120       | main     |       0.350 | calibrate_threshold标定({'recall': 0.3333333333333333, 'lead_med': 35.5, 'false_day': 2.5168958284782104, 'duty': 4.101608016779306})   |
|         20 |    1.000 |   1151.000 |       1.311 |       13 |  6.103 | gru_h192_w120_s10       | gru_h192_w120       | reheat   |       0.650 | calibrate_threshold标定({'recall': 0.7142857142857143, 'lead_med': 12.0, 'false_day': 3.691447215101375, 'duty': 7.620601258447915})    |
|          1 |    0.000 |    nan     |       0.983 |        6 |  6.103 | gru_h192_w120_s2026     | gru_h192_w120       | main     |       0.350 | calibrate_threshold标定({'recall': 0.16666666666666666, 'lead_med': 29.0, 'false_day': 1.006758331391284, 'duty': 1.0254020041948264})  |
|         20 |    1.000 |    172.000 |       1.311 |       17 |  6.103 | gru_h192_w120_s2026     | gru_h192_w120       | reheat   |       0.650 | calibrate_threshold标定({'recall': 0.6571428571428571, 'lead_med': 13.0, 'false_day': 5.956653460731764, 'duty': 12.75926357492426})    |
|          1 |    1.000 |    542.000 |       2.130 |       14 |  6.103 | gru_h192_w120_s42       | gru_h192_w120       | main     |       0.100 | calibrate_threshold标定({'recall': 0.5, 'lead_med': 32.0, 'false_day': 4.698205546492659, 'duty': 10.096714052668377})                  |
|         20 |    0.950 |    192.000 |       1.311 |       16 |  6.103 | gru_h192_w120_s42       | gru_h192_w120       | reheat   |       0.700 | calibrate_threshold标定({'recall': 0.5142857142857142, 'lead_med': 6.0, 'false_day': 3.6075506874854346, 'duty': 4.276392449312515})    |
|          1 |    1.000 |    402.000 |       2.621 |       17 |  6.103 | gru_h256_w120_s42       | gru_h256_w120       | main     |       0.250 | calibrate_threshold标定({'recall': 0.16666666666666666, 'lead_med': 38.0, 'false_day': 1.8457236075506875, 'duty': 2.4353297599627126}) |
|         20 |    0.950 |    213.000 |       0.983 |       14 |  6.103 | gru_h256_w120_s42       | gru_h256_w120       | reheat   |       0.700 | calibrate_threshold标定({'recall': 0.5142857142857142, 'lead_med': 14.5, 'false_day': 3.943136797949196, 'duty': 6.36215334420881})     |
|          1 |    1.000 |     54.000 |       6.062 |       38 |  6.103 | tcn_w120_s10            | tcn_w120            | main     |       0.150 | calibrate_threshold标定({'recall': 0.6666666666666666, 'lead_med': 31.5, 'false_day': 5.956653460731764, 'duty': 14.268235842460964})   |
|         20 |    1.000 |    859.500 |       2.458 |       23 |  6.103 | tcn_w120_s10            | tcn_w120            | reheat   |       0.700 | calibrate_threshold标定({'recall': 0.6, 'lead_med': 10.0, 'false_day': 3.7753437427173155, 'duty': 3.664646935446283})                  |
|          1 |    0.000 |    nan     |       1.147 |        7 |  6.103 | tcn_w120_s2026          | tcn_w120            | main     |       0.250 | calibrate_threshold标定({'recall': 0.5, 'lead_med': 3.0, 'false_day': 4.530412491260779, 'duty': 3.7695175949662083})                   |
|         20 |    1.000 |   1155.000 |       0.492 |        8 |  6.103 | tcn_w120_s2026          | tcn_w120            | reheat   |       0.650 | calibrate_threshold标定({'recall': 0.8571428571428571, 'lead_med': 27.5, 'false_day': 7.634584013050571, 'duty': 14.507107900256349})   |
|          1 |    0.000 |    nan     |       2.785 |       17 |  6.103 | tcn_w120_s42            | tcn_w120            | main     |       0.200 | calibrate_threshold标定({'recall': 0.5, 'lead_med': 6.0, 'false_day': 5.201584712188301, 'duty': 5.779538569098112})                    |
|         20 |    1.000 |   3791.500 |       0.819 |        9 |  6.103 | tcn_w120_s42            | tcn_w120            | reheat   |       0.700 | calibrate_threshold标定({'recall': 0.6571428571428571, 'lead_med': 7.0, 'false_day': 3.691447215101375, 'duty': 3.2160335586110462})    |

## LGBM 区间对照(现算, blend混合口径)

| 目标 | 视野 | n | PICP | 宽度 | RMSE |
|---|---|---|---|---|---|
| main_steam_temp | h3 | 8921 | 44.1% | 0.73 | 0.818 |
| main_steam_temp | h5 | 8919 | 55.1% | 1.18 | 0.998 |
| main_steam_temp | h10 | 8914 | 82.7% | 3.24 | 1.254 |
| main_steam_temp | h15 | 8909 | 88.3% | 3.66 | 1.294 |
| reheat_steam_temp | h3 | 8921 | 41.2% | 1.02 | 1.323 |
| reheat_steam_temp | h5 | 8919 | 42.9% | 1.67 | 2.018 |
| reheat_steam_temp | h10 | 8914 | 63.3% | 4.62 | 3.063 |
| reheat_steam_temp | h15 | 8909 | 70.3% | 6.78 | 3.866 |

## 附注(口径细节, 对抗审查R1后修订)
- rolling 14 天前向窗: 开发机 history/rolling.csv 不足 14 天, 本报告以测试周为唯一前向面(现场侧待影子运行补第二评测面)。
- 事件层口径: over_cls 部署口径 confirm=2/hyst=30, DL 阈值在 valid 段按 calibrate_threshold(误报≤4/天)标定; cls 用部署阈值。
- DL 事件评估在窗末时刻集合上进行(测试周前120min预热+末15min标签保留被剔除, ~1.3%样本), cls 在整周逐分钟 —— 方向对 DL 不利(保守)。
- DLinear 实现为全窗口147通道 flatten 线性(强于规格文字的单变量线性), 对 C4 是更严格的试金石。
- C4 容差: 逐组合胜≥6/8 且均值更低(抗单组合噪声), 与均值判据双保险。
## 结论解读(P1 收口, 供 P2 决策会)

- **no_go 的主因是 C1**: 全部 8 组合 RMSE 超 LGBM×1.05(超 10%~95%), 且
  这不是欠训练 —— lr{1e-4,3e-4,1e-3}×dropout{0.1,0.2,0.4}×hidden{128,192,256}
  ×窗长{90,120} 的 valid 天花板一致卡在 ~0.97, 训练 1~2 epoch 即达顶,
  继续训练只过拟合(valid 1.0→1.86)。当前数据(1月+8月初 训练 / 8月末验证)
  的季节漂移下, 端到端序列模型学不到比 LGBM 特征工程更多的信号。
- **事件头接近持平**: 胜者族 reheat recall 0.98(=0.95/1.00/1.00 三种子均值,
  与cls差1个事件); TCN 族三种子 reheat 全 1.00、误报 0.5~2.5/天(预算5) ——
  事件头单看已达可用区间, 但 RMSE 主门不过, 按 A5 四条全过才 go 的铁律,
  判定 no_go。胜者族取≥2种子家族(R2复核修订), 单种子扫参变体不进主位。
- **止损分支未触发**: 要求 C2+C3 全绿, reheat 差 1 事件未达 —— 不强行
  放水; P2 决策会若要重启事件头路线, 应先补 rolling 前向窗(现场影子侧
  14 天数据)重评, 而不是基于单测试周 20 事件下结论。
- **区间质量**: DL PICP 0.54~0.67(名义80%) 偏保守, 区间宽度显著窄于
  LGBM 分位模型(如 main h10: 1.79 vs 3.24); LGBM 自身前向 PICP 亦仅
  42%~88%, 两者的分位校准都有改进空间, P2 不以区间质量为门禁是对的。
