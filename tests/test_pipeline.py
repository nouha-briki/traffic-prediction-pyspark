from pyspark.sql import Row
from pyspark.sql import functions as F

from src.data_loader import build_spark
from src.features import add_calendar_features
from src.preprocessing import clean_traffic_data


def test_clean_and_calendar_features():
    spark = build_spark("traffic-tests")
    try:
        data = spark.createDataFrame([
            Row(holiday="None", temp=293.15, rain_1h=0.0, snow_1h=0.0,
                clouds_all=20, weather_main="Clear",
                weather_description="clear sky",
                date_time="2018-01-01 08:00:00",
                traffic_volume=5000)
        ])
        cleaned = clean_traffic_data(data.withColumn(
            "event_time",
            F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss")
        ))
        featured = add_calendar_features(cleaned)
        row = featured.first()

        assert row["temp_c"] == 20.0
        assert row["hour"] == 8
        assert row["is_rush_hour"] == 1
        assert row["is_holiday"] == 0
    finally:
        spark.stop()


def test_write_layer_roundtrip(tmp_path):
    from src.run_pipeline import write_layer
    spark = build_spark("traffic-tests-medallion")
    try:
        data = spark.createDataFrame([Row(traffic_volume=5000, hour=8)])
        layer = write_layer(spark, data, tmp_path / "silver" / "traffic")
        assert (tmp_path / "silver" / "traffic").exists()
        assert layer.collect() == data.collect()
    finally:
        spark.stop()
