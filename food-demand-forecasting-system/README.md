# Food Demand Predictor with Spark and Scala

This project forecasts weekly meal orders for fulfillment centers with Apache Spark and Scala. It uses the Kaggle **Food Demand Forecasting** dataset.

## What it predicts

Each training row represents a meal at a fulfillment center in a particular week. The target is `num_orders`. The model uses recent demand, price, promotion, meal, and fulfillment center information to predict order counts.

This dataset supports **weekly demand forecasting by meal and fulfillment center**. It does not contain hourly delivery-zone demand.

## Dataset files

Place these four files in `data/raw/`:

- `train.csv` — historical orders, including `num_orders`
- `test.csv` — future rows where `num_orders` is to be predicted
- `meal_info.csv` — meal category and cuisine
- `fulfilment_center_info.csv` — fulfillment center details

The files are not committed with the project. Download them from the Kaggle dataset page: <https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting>.

## Requirements

- Java 17
- sbt
- Spark 3.5.7 (downloaded automatically by sbt)

The project uses Scala 2.12.18. The Spark dependencies and Java module options are set in `build.sbt`.

On macOS, select Java 17 in the Terminal session before running the project:

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 17)
export PATH="$JAVA_HOME/bin:$PATH"
```

## Run the project

From the project folder:

```bash
# Inspect the source files and joined data
sbt "runMain InspectData"

# Measure a previous-week baseline
sbt "runMain TrainBaseline"

# Train and evaluate the Random Forest on a chronological holdout
sbt "runMain TrainModel"

# Train on all historical data and predict the Kaggle test rows
sbt "runMain PredictFuture"
```

The first run downloads Spark libraries and can take several minutes.

## Evaluation

The model evaluation holds out the latest weeks instead of randomly splitting rows:

- Training: weeks 1–116
- Validation: weeks 117–145
- Validation rows with a prior consecutive week: 90,729

| Method | MAE (orders) | RMSE (orders) |
| --- | ---: | ---: |
| Previous week's orders for the same center and meal | 105.72 | 266.37 |
| Random Forest with previous-week demand and other features | 91.44 | 196.18 |

Lower scores are better. The Random Forest improved both metrics on this validation split. MAE is the average absolute error per center-meal-week row; RMSE gives extra weight to larger errors.

## Outputs

- `outputs/validation_predictions/` — actual and predicted validation values
- `outputs/food-demand-submission.csv` — Kaggle-format predictions with `id,num_orders`
- `models/random-forest-validation/` — model fitted on weeks 1–116 for evaluation
- `models/random-forest-final/` — final model fitted on all historical weeks

The future forecast covers weeks 146–155. For each future week, the model uses the previous week's actual demand when available and then uses its own forecast as the previous-week feature for the following week. The hidden `num_orders` labels in Kaggle's test file are unavailable locally, so a test score cannot be calculated without Kaggle's evaluation results.

## Source

Dataset: [Food Demand Forecasting on Kaggle](https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting).


## Dashboard

Open dashboard.html in a web browser to explore historical weekly orders, validation actual-versus-predicted totals, and the forecast for weeks 146–155. Use the View and Selection controls to filter all charts and validation MAE/RMSE by fulfillment center or meal. The historical chart also supports 26, 52, or 145 weeks. Hover or focus a chart point to see its weekly total.

## Product demo website

The user-facing forecast interface is in `project-demo-site/`. It uses the saved model predictions included in `forecast-data.json`; it does not retrain Spark from the browser.

Start it locally from that folder:

```bash
cd project-demo-site
python3 -m http.server 8000 --bind 127.0.0.1
```

Open <http://localhost:8000>.

The CSV training inputs are not included. Place the four dataset files described above in `data/raw/` before running the Spark jobs.
