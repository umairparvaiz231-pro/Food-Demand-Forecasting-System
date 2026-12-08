import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions.{abs, avg, col, lag, lit, max, pow, sqrt}

object TrainBaseline {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("Food Demand Predictor - Baseline")
      .master("local[*]")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val orders = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("data/raw/train.csv")

    val maxWeek = orders.agg(max("week")).first().getInt(0)
    val cutoffWeek = (maxWeek * 0.8).toInt

    // Hold out the latest weeks so evaluation resembles forecasting the future.
    val previousWeekWindow = Window
      .partitionBy("center_id", "meal_id")
      .orderBy("week")

    val withPreviousWeek = orders
      .withColumn("previous_week", lag(col("week"), 1).over(previousWeekWindow))
      .withColumn("previous_orders", lag(col("num_orders"), 1).over(previousWeekWindow))

    val validation = withPreviousWeek
      .filter(col("week") > lit(cutoffWeek))
      .filter(col("previous_week") === col("week") - lit(1))
      .withColumn("error", col("num_orders") - col("previous_orders"))

    val metrics = validation.agg(
      avg(abs(col("error"))).as("mae"),
      sqrt(avg(pow(col("error"), 2))).as("rmse")
    ).first()

    println(s"Weeks in the dataset: 1 to $maxWeek")
    println(s"Training period: weeks 1 to $cutoffWeek")
    println(s"Validation period: weeks ${cutoffWeek + 1} to $maxWeek")
    println(s"Validation rows with a previous-week match: ${validation.count()}")
    println(f"Baseline MAE: ${metrics.getAs[Double]("mae")}%.2f orders")
    println(f"Baseline RMSE: ${metrics.getAs[Double]("rmse") }%.2f orders")

    spark.stop()
  }
}
