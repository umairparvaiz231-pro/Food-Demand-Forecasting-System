import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions.sum

object InspectData {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("Food Demand Predictor - Inspect Data")
      .master("local[*]")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val train = spark.read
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

    // Add meal categories and center locations to each historical order record.
    val joined = train
      .join(meals, Seq("meal_id"), "left")
      .join(centers, Seq("center_id"), "left")

    println("Combined training data:")
    joined.printSchema()
    joined.show(5, truncate = false)
    println(s"Number of training rows: ${joined.count()}")

    println("Total orders by week (first 10 weeks):")
    joined
      .groupBy("week")
      .agg(sum("num_orders").as("weekly_orders"))
      .orderBy("week")
      .show(10, truncate = false)

    spark.stop()
  }
}
