# Alpha screen: literature factors (batch 4)

Signs predicted before the run (docs/PREREGISTRATION.md). `top-Q active` is the best fifth by the signed factor, gross, per 42-session period against the eligible universe. FM controls: log size, mom_126d, volatility_63d, turnover_21d, amihud_21d, high_52w_proximity, rolling_beta_60d, dy, ind_share_20.

| factor        | sign   |   dates |   stocks |      IC |    IC t |   top-Q active |   active t |   FM slope |    FM t |   FM slope 2016+ |   FM t 2016+ | pass   |
|:--------------|:-------|--------:|---------:|--------:|--------:|---------------:|-----------:|-----------:|--------:|-----------------:|-------------:|:-------|
| hv_inst_60    | +      |      81 |      479 |  0.0045 |  0.5851 |         0.0001 |     0.0353 |    -0.0152 | -2.6646 |          -0.0051 |      -0.9079 | False  |
| hv_frg_60     | +      |      81 |      482 |  0.0162 |  2.2184 |         0.0071 |     2.5989 |    -0.0044 | -0.8094 |           0.0031 |       0.5221 | False  |
| limit_hits_60 | -      |      81 |      499 |  0.0782 |  7.8065 |       nan      |   nan      |     0.0913 |  3.9782 |           0.089  |       3.5314 | True   |
| ivol_60       | -      |      81 |      499 |  0.1071 |  5.9308 |         0.0033 |     0.7139 |     0.0733 |  1.6746 |           0.1003 |       2.2266 | False  |
| skew_60       | -      |      81 |      499 |  0.0542 |  5.2653 |         0.0023 |     0.7111 |     0.0083 |  0.9453 |           0.0081 |       0.7714 | False  |
| net_issue_252 | -      |      81 |      470 |  0.0588 |  6.1736 |         0.0061 |     2.0882 |     0.0185 |  2.8453 |           0.0155 |       1.9932 | False  |
| asset_growth  | -      |      56 |      488 |  0.0116 |  1.0954 |        -0.0013 |    -0.3389 |     0.0037 |  0.4389 |           0.0037 |       0.4389 | False  |
| season_1_5    | +      |      81 |      470 | -0.0072 | -0.7049 |        -0.0015 |    -0.4155 |    -0.0088 | -1.1093 |          -0.0128 |      -1.3953 | False  |
