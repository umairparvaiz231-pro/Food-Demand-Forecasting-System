import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.PipelineStage
import org.apache.spark.ml.feature.{OneHotEncoder, StringIndexer, VectorAssembler}
import org.apache.spark.ml.regression.RandomForestRegressor
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions.{col, lag, lit, max}

object PredictFuture {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("Food Demand Predictor - Future Forecast")
      .master("local[*]")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val orders = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("data/raw/train.csv")
    val test = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("data/raw/test.csv")
    val meals = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("data/raw/meal_info.csv")
    val centers = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("data/raw/fulfilment_center_info.csv")

    // Prepare training rows with last week's demand as a feature.
    val trainingWindow = Window
      .partitionBy("center_id", "meal_id")
      .orderBy("week")
    val trainingData = orders
      .withColumn("previous_week", lag(col("week"), 1).over(trainingWindow))
      .withColumn("previous_orders", lag(col("num_orders"), 1).over(trainingWindow))
      .filter(col("previous_week") === col("week") - lit(1))
      .join(meals, Seq("meal_id"), "left")
      .join(centers, Seq("center_id"), "left")
      .withColumn("center_id_category", col("center_id").cast("string"))
      .withColumn("meal_id_category", col("meal_id").cast("string"))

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

    println("Training final model on all available historical weeks...")
    val model = pipeline.fit(trainingData)
    model.write.overwrite().save("models/random-forest-final")

    val latestTrainingWeek = orders.agg(max("week")).first().getInt(0)
    var previousDemand = orders
      .filter(col("week") === lit(latestTrainingWeek))
      .select(
        col("center_id"),
        col("meal_id"),
        col("num_orders").cast("double").as("previous_orders")
      )

    val futureWeeks = test.select("week").distinct().collect().map(_.getInt(0)).sorted
    var allPredictions: Option[DataFrame] = None

    futureWeeks.foreach { week =>
      println(s"Predicting week $week...")
      val weekRows = test
        .filter(col("week") === lit(week))
        .join(meals, Seq("meal_id"), "left")
        .join(centers, Seq("center_id"), "left")
        .withColumn("center_id_category", col("center_id").cast("string"))
        .withColumn("meal_id_category", col("meal_id").cast("string"))
        .join(previousDemand, Seq("center_id", "meal_id"), "left")

      val weekPredictions = model.transform(weekRows)
        .select("id", "week", "center_id", "meal_id", "prediction")
        .cache()

      allPredictions = Some(allPredictions match {
        case Some(previous) => previous.unionByName(weekPredictions)
        case None => weekPredictions
      })

      // Use this week's forecast as the lag feature for the following week.
      previousDemand = weekPredictions.select(
        col("center_id"),
        col("meal_id"),
        col("prediction").cast("double").as("previous_orders")
      )
    }

    val predictions = allPredictions.get
    predictions
      .select(col("id"), col("prediction").cast("double").as("num_orders"))
      .orderBy("id")
      .coalesce(1)
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv("outputs/future_predictions")

    println(s"Predicted ${predictions.count()} test rows.")
    println("Saved final model to models/random-forest-final")
    println("Saved Kaggle submission file to outputs/future_predictions")
    spark.stop()
  }
}
