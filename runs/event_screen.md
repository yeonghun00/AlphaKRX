# Alpha screen: filing events and overnight/intraday returns

Signs predicted before the run. `active` is per 42-session period against the eligible universe, gross, positive when the predicted direction holds. FM controls: log size, mom_126d, volatility_63d, turnover_21d, amihud_21d, high_52w_proximity, rolling_beta_60d, dy, ind_share_20.

| factor            | sign   |   dates |   share picked |   active |   active t |   FM slope |    FM t |   FM slope 2016+ |   FM t 2016+ | pass   |
|:------------------|:-------|--------:|---------------:|---------:|-----------:|-----------:|--------:|-----------------:|-------------:|:-------|
| buyback           | +      |      81 |         0.1142 |   0.0079 |     2.4694 |     0.0199 |  1.7377 |           0.0273 |       2.5958 | False  |
| cancel            | +      |      44 |         0.0443 |   0.023  |     2.5965 |     0.0508 |  1.8934 |           0.0508 |       1.8934 | False  |
| treasury_sale     | -      |      81 |         0.0867 |  -0.0098 |    -2.4419 |    -0.0167 | -1.4774 |          -0.0214 |      -1.6399 | False  |
| rights_issue      | -      |      81 |         0.0485 |   0.0225 |     3.2084 |     0.0591 |  3.2484 |           0.0312 |       1.5569 | True   |
| convertible       | -      |      81 |         0.0457 |   0.0075 |     0.8364 |     0.0408 |  2.2516 |           0.0518 |       2.6664 | False  |
| contract          | +      |      81 |         0.1368 |   0.0036 |     0.8128 |     0.0195 |  1.4699 |           0.0376 |       2.8512 | False  |
| owner_change      | -      |      80 |         0.0301 |   0.015  |     2.1515 |     0.037  |  2.3735 |           0.038  |       2.1682 | False  |
| earnings_reaction | +      |      81 |         0.2019 |   0.0003 |     0.122  |     0.0029 |  0.3871 |          -0.0035 |      -0.4085 | False  |
| overnight_60      | -      |      81 |         0.2008 |  -0.0003 |    -0.0913 |     0.0172 |  1.9422 |           0.0099 |       0.9567 | False  |
| intraday_60       | +      |      81 |         0.2007 |  -0.0034 |    -0.9763 |    -0.0156 | -1.6158 |          -0.0223 |      -1.8777 | False  |
| max_ret_21        | -      |      81 |         0.2009 |   0.004  |     0.922  |     0.0224 |  2.3139 |           0.0307 |       2.8938 | False  |
