"""Configuration centralisée, portable et déterministe du projet."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv.gz"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
# Architecture Medallion : brut -> nettoyé -> prêt pour le ML (Parquet)
BRONZE_DIR = DATA_PROCESSED / "bronze"
SILVER_DIR = DATA_PROCESSED / "silver"
GOLD_DIR = DATA_PROCESSED / "gold"
STREAM_INPUT = PROJECT_ROOT / "data" / "stream_input"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

SEED = 42
TEST_FRACTION = 0.20
VALIDATION_FRACTION_OF_TRAIN = 0.20
DATETIME_FORMAT = "yyyy-MM-dd HH:mm:ss"
TARGET = "traffic_volume"
CATEGORICAL_COLUMNS = ["holiday", "weather_main", "weather_description"]
NUMERIC_COLUMNS = ["temp_c", "rain_1h", "snow_1h", "clouds_all"]
TIME_COLUMNS = [
    "hour", "day_of_week", "month", "is_weekend", "is_holiday", "is_rush_hour",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
]
LAG_COLUMNS = ["lag_1h", "lag_24h", "lag_168h", "rolling_mean_24h"]

def ensure_directories() -> None:
    """Crée les répertoires de sortie nécessaires sans dépendre d'un chemin machine."""
    for path in (DATA_PROCESSED, STREAM_INPUT, MODELS_DIR / "regression",
                 MODELS_DIR / "classification", FIGURES_DIR, RESULTS_DIR, CHECKPOINT_DIR):
        path.mkdir(parents=True, exist_ok=True)
