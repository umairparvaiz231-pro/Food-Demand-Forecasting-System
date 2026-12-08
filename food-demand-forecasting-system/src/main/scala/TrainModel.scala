import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.PipelineStage
import org.apache.spark.ml.evaluation.RegressionEvaluator
import org.apache.spark.ml.feature.{OneHotEncoder, StringIndexer, VectorAssembler}
import org.apache.spark.ml.regression.RandomForestRegressor
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions.{col, lag, lit, max}

object TrainModel {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("Food Demand Predictor - Random Forest")
      .master("local[*]")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val orders = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("data/raw/train.csv")

    val meals = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("data/raw/meal_info.csv")

    val centers = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("data/raw/fulfilment_center_info.csv")

    val joined = orders
      .join(meals, Seq("meal_id"), "left")
      .join(centers, Seq("center_id"), "left")
      .withColumn("center_id_category", col("center_id").cast("string"))
      .withColumn("meal_id_category", col("meal_id").cast("string"))

    // Add the previous week's observed demand for the same meal and center.
    val previousWeekWindow = Window
      .partitionBy("center_id", "meal_id")
      .orderBy("week")
    val data = joined
      .withColumn("previous_week", lag(col("week"), 1).over(previousWeekWindow))
      .withColumn("previous_orders", lag(col("num_orders"), 1).over(previousWeekWindow))
      .filter(col("previous_week") === col("week") - lit(1))

    // Keep the latest 20% of weeks aside to mimic predicting future demand.
    val maxWeek = orders.agg(max("week")).first().getInt(0)
    val cutoffWeek = (maxWeek * 0.8).toInt
    val training = data.filter(col("week") <= lit(cutoffWeek))
    val validation = data.filter(col("week") > lit(cutoffWeek))

    val categoricalColumns = Array(
      "center_id_category", "meal_id_category", "category", "cuisine", "center_type"
    )
    val indexedColumns = categoricalColumns.map(_ + "_index")
    val encodedColumns = categoricalColumns.map(_ + "_encoded")

    val indexers: Array[PipelineStage] = categoricalColumns.map { inputColumn =>
      new StringIndexer()
        .setInputCol(inputColumn)
        .setOutputCol(inputColumn + "_index")
        .setHandleInvalid("keep")
    }

    val encoder = new OneHotEncoder()
      .setInputCols(indexedColumns)
      .setOutputCols(encodedColumns)
      .setHandleInvalid("keep")

    val numericColumns = Array(
      "week", "checkout_price", "base_price", "emailer_for_promotion",
      "homepage_featured", "op_area", "city_code", "region_code", "previous_orders"
    )

    val assembler = new VectorAssembler()
      .setInputCols(numericColumns ++ encodedColumns)
      .setOutputCol("features")
      .setHandleInvalid("keep")

    val randomForest = new RandomForestRegressor()
      .setLabelCol("num_orders")
      .setFeaturesCol("features")
      .setPredictionCol("prediction")
      .setNumTrees(30)
      .setMaxDepth(8)
      .setSeed(42)

    val pipeline = new Pipeline()
      .setStages(indexers ++ Array[PipelineStage](encoder, assembler, randomForest))

    println(s"Training Random Forest with weeks 1 to $cutoffWeek...")
    val model = pipeline.fit(training)

    val validationPredictions = model.transform(validation)

    // Score on exactly the rows used by the previous-week baseline.
    val baselineKeys = orders
      .withColumn("previous_week", lag(col("week"), 1).over(previousWeekWindow))
      .filter(col("week") > lit(cutoffWeek))
      .filter(col("previous_week") === col("week") - lit(1))
      .select("center_id", "meal_id", "week")

    val comparablePredictions = validationPredictions
      .join(baselineKeys, Seq("center_id", "meal_id", "week"), "inner")

    val maeEvaluator = new RegressionEvaluator()
      .setLabelCol("num_orders")
      .setPredictionCol("prediction")
      .setMetricName("mae")
    val rmseEvaluator = new RegressionEvaluator()
      .setLabelCol("num_orders")
      .setPredictionCol("prediction")
      .setMetricName("rmse")

    val rowCount = comparablePredictions.count()
    val mae = maeEvaluator.evaluate(comparablePredictions)
    val rmse = rmseEvaluator.evaluate(comparablePredictions)

    println(s"Training weeks: 1 to $cutoffWeek")
    println(s"Validation weeks: ${cutoffWeek + 1} to $maxWeek")
    println(s"Comparable validation rows: $rowCount")
    println(f"Random Forest MAE: $mae%.2f orders")
    println(f"Random Forest RMSE: $rmse%.2f orders")
    println("Compare these scores with the baseline: MAE 105.72, RMSE 266.37.")

    model.write.overwrite().save("models/random-forest-validation")
    comparablePredictions
      .select("week", "center_id", "meal_id", "num_orders", "prediction")
      .coalesce(1)
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv("outputs/validation_predictions")

    println("Saved the evaluated pipeline to models/random-forest-validation")
    println("Saved actual and predicted validation orders to outputs/validation_predictions")

    spark.stop()
  }
}
