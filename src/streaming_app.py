"""Application Spark Structured Streaming de prédiction en continu sans variables de retard."""
import argparse
import json
import logging
from pathlib import Path
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession, functions as F
from .config import CHECKPOINT_DIR, MODELS_DIR, RESULTS_DIR, STREAM_INPUT
from .data_loader import TRAFFIC_SCHEMA
from .features import add_calendar_features
from .preprocessing import clean_traffic_data

LOGGER = logging.getLogger(__name__)

def run_stream(spark: SparkSession, input_dir: Path = STREAM_INPUT, once: bool = False) -> None:
    """Lit des fichiers CSV, applique les modèles sauvegardés, puis écrit résultats et fenêtres."""
    regression_path = MODELS_DIR / "regression" / "streaming_no_lags"
    classification_path = MODELS_DIR / "classification" / "best"
    if not regression_path.exists() or not classification_path.exists():
        raise FileNotFoundError("Modèles absents : exécutez d'abord le pipeline d'entraînement.")
    raw = (spark.readStream.schema(TRAFFIC_SCHEMA).option("header", True)
           .option("maxFilesPerTrigger", 1).csv(str(input_dir)))
    prepared = add_calendar_features(clean_traffic_data(raw))
    reg_model = PipelineModel.load(str(regression_path))
    cls_model = PipelineModel.load(str(classification_path))
    reg_output = reg_model.transform(prepared).select(*prepared.columns, F.col("prediction").alias("predicted_volume"))
    enriched = cls_model.transform(reg_output).withColumnRenamed("prediction", "predicted_congestion_class")
    result_dir = RESULTS_DIR / "stream_predictions"
    trigger = {"availableNow": True} if once else None
    writer = (enriched.select("event_time", "traffic_volume", "predicted_volume", "predicted_congestion_class", "weather_main")
              .writeStream.format("json").outputMode("append").option("path", str(result_dir))
              .option("checkpointLocation", str(CHECKPOINT_DIR / "predictions")))
    if trigger: writer = writer.trigger(**trigger)
    prediction_query = writer.start()
    aggregated = (enriched.withWatermark("event_time", "2 hours")
                  .groupBy(F.window("event_time", "1 hour"), "predicted_congestion_class")
                  .agg(F.avg("predicted_volume").alias("mean_predicted_volume"), F.count("*").alias("events")))
    agg_writer = (aggregated.writeStream.format("console").outputMode("complete")
                  .option("truncate", False).option("checkpointLocation", str(CHECKPOINT_DIR / "window_stats")))
    if trigger: agg_writer = agg_writer.trigger(**trigger)
    aggregate_query = agg_writer.start()
    if once:
        prediction_query.awaitTermination()
        aggregate_query.awaitTermination()
    else:
        spark.streams.awaitAnyTermination()

if __name__ == "__main__":
    from .data_loader import build_spark
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Traite les fichiers actuellement disponibles puis s'arrête.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_stream(build_spark("traffic-streaming"), once=args.once)
