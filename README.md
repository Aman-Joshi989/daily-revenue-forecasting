# Daily Revenue Forecasting — Online Retail II

Forecasting daily revenue seven days ahead, and testing whether a model earns its keep against
the forecast you get for free.

**Headline result:** LightGBM reaches **WAPE 0.385** and **MASE 0.694** across 367 rolling-origin
forecasts — a 31% reduction in error against seasonal naive.

---

## Why this is methodologically different

Cross-sectional modelling habits silently break on time series:

- **k-fold CV is invalid.** Shuffling puts future observations in the training set. Validation here
  is **rolling-origin backtesting**: train on everything up to day *t*, forecast day *t+7*, advance,
  refit weekly as a production schedule would. 367 origins, no future data in any training set.
- **The mean is the wrong baseline.** On strongly weekly data the benchmark is **seasonal naive** —
  same weekday last week. It costs nothing and is hard to beat. Every result is reported as MASE
  against it.
- **Lags must be shifted by the horizon.** The target is revenue 7 days ahead, so every lag is
  additionally offset so the model only sees what would actually be known at forecast time. Getting
  this wrong is the most common leak in forecasting code and produces excellent, worthless scores.

## Data

[Online Retail II](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) (UCI, CC0) —
1,067,371 transaction lines, December 2009 to December 2011, aggregated to daily revenue.

Rows without a customer ID are **kept** here, unlike the purchase-value project in the companion
repo. Revenue is revenue whether or not the buyer was identified; dropping a quarter of
transactions would understate every day.

### Saturday is not a forecasting problem

| Weekday | Mean revenue | Zero-revenue days |
|---|---|---|
| Mon | 34,712 | 11 / 105 |
| Tue | 39,489 | 2 / 106 |
| Wed | 33,979 | 2 / 106 |
| Thu | 40,626 | 3 / 106 |
| Fri | 31,858 | 7 / 106 |
| **Sat** | **93** | **104 / 105** |
| Sun | 17,591 | 6 / 105 |

The business does not trade on Saturdays. Leaving them in would let every model look good by
predicting zero once a week — a free 14% of observations scored perfectly. They are removed, giving
**634 trading days**.

#### The one Saturday that did trade

**2009-12-05** is the single exception: 402 line items, 32 invoices, zero cancellations,
£9,803 revenue. It is a genuine trading day, not a data-quality artefact — almost certainly a
one-off Saturday opening in the first week of the series, never repeated across the following
104 Saturdays.

It is still excluded, for a reason specific to this feature set rather than convenience:

1. **The lags are positional trading-day lags.** With Saturdays absent the week is a regular
   six-trading-day cycle, so `lag_6` means "same weekday last week". A single irregular Saturday
   desynchronises that correspondence for every subsequent row.
2. **It cannot bias the evaluation.** The first forecast origin is 2010-10-07; 2009-12-05 is ten
   months earlier, so it can only ever appear in training data.
3. **Including it measurably hurts**, consistent with (1) rather than with discarding signal:

   | Series | Origins | WAPE | MASE |
   |---|---|---|---|
   | Saturdays excluded (published) | 367 | **0.3849** | **0.694** |
   | 2009-12-05 included | 368 | 0.4086 | 0.738 |

   The +0.024 WAPE penalty is about the same size as the entire contribution of feature
   engineering, which is what a broken lag alignment would predict.

So: a valid observation, excluded as a deliberate modelling assumption about calendar regularity,
documented rather than silently dropped. A model using date-keyed rather than positional lags
would not need this exclusion.

## Features

26 features, all computed from information available strictly before the forecast day:

- trading-day lags at 1, 2, 3, 6, 12, 18, 24, 30
- rolling mean and standard deviation over 6, 12, 24, 60 days, each shifted to exclude the current day
- a short-over-long trend ratio
- lagged order and unit counts
- calendar features of the **target** day (day of week, month, cyclical day-of-year, Q4 and
  weekday flags) — legitimately known in advance

## Results

367 rolling origins, 2010-10-07 to 2011-12-08:

| Model | MAE | RMSE | WAPE | MASE |
|---|---|---|---|---|
| **LightGBM** | 14,112 | 21,369 | **0.3849** | **0.694** |
| Gradient Boosting | 14,873 | 23,867 | 0.4057 | 0.731 |
| Ridge | 15,712 | 25,067 | 0.4286 | 0.772 |
| Seasonal naive | 20,341 | 28,514 | 0.5549 | 1.000 |
| Naive | 21,464 | 29,967 | 0.5855 | 1.055 |

LightGBM cuts error 31% below the free forecast (WAPE 0.3849 against seasonal naive's 0.5549).

## Where does the gain actually come from? (ablation)

The obvious reading — Ridge also beats seasonal naive, so the features must be doing the work —
turns out to be wrong. Running the arms separately (`feature_ablation.py`, same 367 origins):

| Arm | WAPE | MASE |
|---|---|---|
| Seasonal naive | 0.5549 | 1.000 |
| Ridge, lag-1 + weekday only | 0.4519 | 0.815 |
| Ridge, lags only | 0.4767 | 0.859 |
| Ridge, full features | 0.4286 | 0.772 |
| LightGBM, lag-1 + weekday only | 0.4281 | 0.772 |
| **LightGBM, full features** | **0.3849** | **0.694** |

Decomposing the total 0.1699 WAPE improvement over seasonal naive:

| Source | Contribution |
|---|---|
| Using any model at all (one lag + weekday, linear) | **61%** |
| Nonlinearity (Ridge → LightGBM, same features) | **26%** |
| Engineered features (within Ridge) | **14%** |

**This reversed my initial reading.** The nonlinear model contributes roughly twice what the
feature engineering does, and the single largest step is simply moving from a seasonal-naive rule
to any fitted model on one lag and a weekday indicator. Engineered lags and rolling statistics
help, but they are the smallest of the three effects.

Worth stating plainly because the opposite is the more flattering story, and it is the one I would
have written without running the ablation.

## Where the error lives

**By season:**

| Period | n | WAPE (LightGBM) | WAPE (seasonal naive) | Mean actual |
|---|---|---|---|---|
| Jan–Sep | 234 | 0.373 | 0.587 | 27,997 |
| Oct–Dec | 133 | 0.396 | 0.525 | 51,901 |

Q4 error is only slightly worse in relative terms despite revenue nearly doubling — the model
handles the seasonal ramp. In absolute terms Q4 errors are far larger, which is what a stock
planner would feel.

**By weekday:**

| Day | n | WAPE | Mean actual |
|---|---|---|---|
| Mon | 61 | 0.352 | 44,714 |
| Tue | 61 | 0.284 | 38,224 |
| Wed | 61 | 0.304 | 44,879 |
| Thu | 62 | 0.372 | 36,727 |
| **Fri** | 61 | **0.830** | **17,753** |
| Sun | 61 | 0.426 | 37,660 |

**Friday is the failure mode.** WAPE of 0.83, more than double any other day, on the lowest
revenue base. The business appears to wind down into the weekend in a way the model cannot time,
and because Friday revenue is small, the percentage error inflates. Any operational use of this
forecast should treat Friday separately, or model it apart from the rest of the week.

## What this supports

Seven-day-ahead revenue planning at roughly 38% WAPE — useful for staffing and stock-ordering
decisions at weekly granularity. It is not precise enough for daily cash forecasting, and Friday
should not be relied on at all.

## Limitations

1. Two years of history. One Q4 peak in the backtest window is not enough to claim the model
   handles seasonality in general.
2. One retailer, one country, one product category. No evidence of generalisation.
3. No promotions, pricing, stock-out or marketing data, so the model cannot distinguish demand
   from availability or from campaigns that drove it.
4. The 7-day horizon is fixed. Longer horizons were not tested and would very likely be worse.

## Reproducing

```bash
pip install pandas numpy scikit-learn lightgbm matplotlib
# download online_retail_II.csv from the Kaggle link above, place it beside the notebook
jupyter notebook daily_revenue_forecasting.ipynb
```

Seed fixed at 42. The backtest takes a few minutes — it fits three models at every refit point.
