# Parcel Promise

Predict whether a newly accepted (synthetic) parcel order will arrive late.

- **Target:** `late_delivery` = 1 if the real delivery time is longer than `promised_hours`, otherwise 0. About 31.7% of training orders are late.
- **Prediction time:** the moment the order is accepted. Every feature below is known or forecast at that point.
- **What to submit:** the *probability* that an order is late (not a yes/no label).

## Files

| File | Contents |
|---|---|
| `train.csv` | 40,000 orders with the target `late_delivery` |
| `test.csv` | 10,000 orders, same columns but no target |
| `sample_submission.csv` | Example of the submission format (every probability = 0.5) |
| `starter_notebook.ipynb` | Step-by-step starter notebook (load, split, model, evaluate, submit); needs pandas and scikit-learn |

## Columns

`record_id` is only an ID. Do not use it as a feature.

| Column | Type | Meaning | Range / values in the data |
|---|---|---|---|
| `distance_km` | float | Delivery distance in km | 1.05 – 800 |
| `parcel_weight_kg` | float | Parcel weight in kg | 0.1 – 30 |
| `parcel_volume_l` | float | Parcel volume in litres | 0.2 – 150 |
| `service_level` | category | Service tier | `economy`, `standard`, `express` |
| `promised_hours` | int | Promised delivery time in hours | 7 – 84 |
| `origin_zone` | category | Pickup area type | `urban`, `suburban`, `rural` |
| `destination_zone` | category | Delivery area type | `urban`, `suburban`, `rural` |
| `road_type` | category | Main road type on the route | `highway`, `mixed`, `local` |
| `order_hour` | int | Hour of day the order was accepted | 0 – 23 |
| `order_weekday` | int | Day of week the order was accepted | 0 – 6 |
| `depot_load_ratio` | float | How busy the depot is (1.0 = normal load) | 0.2 – 2.0 |
| `staffing_ratio` | float | Staffing level versus need (1.0 = fully staffed) | 0.4 – 1.4, **can be missing** |
| `forecast_rain_mm` | float | Forecast rainfall in mm | 0 – 100, **can be missing** |
| `forecast_traffic_index` | float | Forecast traffic congestion | 0 – 1, **can be missing** |
| `pickup_backlog_hours` | float | Hours of pickup backlog at acceptance | 0 – about 12.7 |

Missing values are empty cells. Only the three columns marked above have them (about 4–5% of rows each). Descriptions of the ratio and index columns are based on their names and value ranges.

## Metric

**Mean binary log loss** (lower is better). For each order with true label `y` and submitted probability `p`:

```
q = min(max(p, 1e-15), 1 - 1e-15)
loss = -(y * ln(q) + (1 - y) * ln(1 - q))
```

The score is the average loss over all orders. For reference, always predicting the training late rate (0.317) scores about 0.62.

## Submission format

A CSV with exactly this header and one row for every `record_id` in `test.csv`:

```
record_id,late_probability
```

Each probability must be a number between 0 and 1. No blanks, NaN, or extra columns. Row order does not matter.

## Quick start

Put `starter_notebook.ipynb` in the same folder as `train.csv` and `test.csv`, then run the cells from top to bottom. It prints the validation log loss (on 20% of the training data) and writes `submission.csv`. If your files are in another folder, change `root_dir` in the "load data" cell.

## Rules

- You may use any open-source library or model, for example scikit-learn, XGBoost, LightGBM, or PyTorch.- Your model must output a probability between 0 and 1. Logistic regression and gradient-boosted classifiers do this directly. If you use a regression model (such as linear regression), clip its outputs to [0, 1] and keep them away from exactly 0 or 1, because a confident wrong answer is heavily penalised by log loss.
- Learn only from `train.csv`. No outside data.
- Do not use `record_id` or row position as a feature.
- Fit all preprocessing and model choices on training data only. Use test features only for the final predictions.
