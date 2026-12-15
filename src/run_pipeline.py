"""Point d'entrée : EDA, modèles batch, simulation de fichiers et rapport factuel."""
import argparse
import json
import logging
from .config import RESULTS_DIR, TEST_FRACTION, ensure_directories
from .data_loader import build_spark, load_traffic_data
from .eda import run_eda
from .features import add_calendar_features, add_lag_features
from .preprocessing import clean_traffic_data
from .simulate_stream import prepare_stream_files
from .train_classification import train_classifiers
from .train_regression import chronological_split, train_regressors

def main(skip_eda: bool = False) -> None:
    """Exécute intégralement la chaîne batch, sans lancer le streaming bloquant."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    ensure_directories()
    spark = build_spark("traffic-batch-pipeline")
    try:
        raw = load_traffic_data(spark)
        cleaned = clean_traffic_data(raw).cache()
        calendar = add_calendar_features(cleaned).cache()
        if not skip_eda:
            run_eda(cleaned)
        with_lags = add_lag_features(calendar).cache()
        regression_lags = train_regressors(with_lags, include_lags=True, test_fraction=TEST_FRACTION)
        regression_stream = train_regressors(calendar, include_lags=False, test_fraction=TEST_FRACTION)
        classification = train_classifiers(calendar, test_fraction=TEST_FRACTION)
        _, test, _ = chronological_split(calendar, TEST_FRACTION)
        batches = prepare_stream_files(test)
        results = {"regression_with_lags": regression_lags, "regression_streaming": regression_stream,
                   "classification": classification, "stream_files": batches}
        (RESULTS_DIR / "run_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    finally:
        spark.stop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-eda", action="store_true")
    main(skip_eda=parser.parse_args().skip_eda)
