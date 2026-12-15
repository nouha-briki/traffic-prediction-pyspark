"""Simulation déterministe de l'arrivée de fichiers horaires pour Structured Streaming."""
import shutil
from pathlib import Path
import pandas as pd
from pyspark.sql import DataFrame
from .config import STREAM_INPUT

def prepare_stream_files(test_data: DataFrame, batch_size: int = 240, destination: Path = STREAM_INPUT) -> int:
    """Découpe le jeu de test chronologique en CSV déposables progressivement.

    Pandas n'est utilisé que pour écrire de petits fichiers de la simulation; les
    transformations et prédictions restent réalisées par Spark.
    """
    if destination.exists():
        for file in destination.glob("*.csv"):
            file.unlink()
    destination.mkdir(parents=True, exist_ok=True)
    columns = ["holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main", "weather_description", "date_time", "traffic_volume"]
    pdf = test_data.select(columns).orderBy("event_time").toPandas()
    for index, start in enumerate(range(0, len(pdf), batch_size)):
        pdf.iloc[start:start + batch_size].to_csv(destination / f"batch_{index:03d}.csv", index=False)
    return (len(pdf) + batch_size - 1) // batch_size
