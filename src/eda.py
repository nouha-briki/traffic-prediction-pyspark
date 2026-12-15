"""Exploration reproductible des données UCI et génération des figures du rapport."""
import json
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.sql import DataFrame, functions as F
from .config import FIGURES_DIR, RESULTS_DIR
from .data_loader import quality_profile

LOGGER = logging.getLogger(__name__)

def _save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

def run_eda(data: DataFrame) -> dict:
    """Calcule profil/agrégats Spark et crée six figures à partir d'agrégats limités."""
    profile = quality_profile(data)
    summary = {row["summary"]: {k: row[k] for k in ("temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume")}
               for row in data.select("temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume").summary().collect()}
    profile["descriptive_statistics"] = summary
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "data_quality.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # Collecte limitée aux colonnes de graphique; les calculs principaux restent Spark.
    sample = data.select("traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main", "event_time").toPandas()
    sample["hour"] = sample.event_time.dt.hour
    sample["day"] = sample.event_time.dt.day_name()
    sample["month"] = sample.event_time.dt.month
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(8, 4)); sns.histplot(sample, x="traffic_volume", bins=40, kde=True, ax=ax); ax.set_title("Distribution du volume de trafic"); _save(fig, "traffic_distribution.png")
    fig, ax = plt.subplots(figsize=(8, 4)); sns.lineplot(data=sample.groupby("hour", as_index=False).traffic_volume.mean(), x="hour", y="traffic_volume", marker="o", ax=ax); ax.set_title("Trafic moyen par heure"); _save(fig, "traffic_by_hour.png")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    fig, ax = plt.subplots(figsize=(9, 4)); sns.barplot(data=sample, x="day", y="traffic_volume", order=order, errorbar=None, ax=ax); ax.tick_params(axis="x", rotation=30); ax.set_title("Trafic moyen par jour"); _save(fig, "traffic_by_day.png")
    fig, ax = plt.subplots(figsize=(8, 4)); sns.lineplot(data=sample.groupby("month", as_index=False).traffic_volume.mean(), x="month", y="traffic_volume", marker="o", ax=ax); ax.set_title("Trafic moyen par mois"); _save(fig, "traffic_by_month.png")
    top_weather = sample.weather_main.value_counts().head(8).index
    fig, ax = plt.subplots(figsize=(9, 4)); sns.boxplot(data=sample[sample.weather_main.isin(top_weather)], x="weather_main", y="traffic_volume", ax=ax); ax.tick_params(axis="x", rotation=25); ax.set_title("Trafic selon la météo"); _save(fig, "traffic_by_weather.png")
    fig, ax = plt.subplots(figsize=(6, 5)); sns.heatmap(sample[["traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all"]].corr(), annot=True, cmap="coolwarm", center=0, ax=ax); ax.set_title("Corrélations numériques"); _save(fig, "correlations.png")
    return profile
