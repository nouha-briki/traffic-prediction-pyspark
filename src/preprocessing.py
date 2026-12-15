"""Nettoyage explicite et traçable des observations trafic."""
from pyspark.sql import DataFrame, functions as F

def clean_traffic_data(data: DataFrame) -> DataFrame:
    """Supprime les doublons exacts et valeurs physiquement impossibles.

    Les valeurs manquantes sont retirées car les neuf colonnes sont nécessaires aux
    modèles. Les bornes météorologiques sont larges et ne filtrent que l'impossible.
    """
    required = ["event_time", "traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all",
                "holiday", "weather_main", "weather_description"]
    if data.isStreaming and "event_time" not in data.columns:
        data = data.withColumn(
            "event_time",
            F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss"),
        )
    # En batch on déduplique exactement. En streaming, la déduplication globale
    # imposerait un état non borné; les fichiers de simulation sont déjà uniques.
    cleaned = (data if data.isStreaming else data.dropDuplicates()).dropna(subset=required)
    cleaned = cleaned.filter(
        (F.col("traffic_volume") >= 0) & (F.col("temp").between(180.0, 340.0)) &
        (F.col("rain_1h") >= 0) & (F.col("snow_1h") >= 0) &
        (F.col("clouds_all").between(0, 100))
    )
    return cleaned.withColumn("temp_c", F.round(F.col("temp") - F.lit(273.15), 2))
