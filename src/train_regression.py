"""Apprentissage chronologique des régressions Spark ML."""
import logging
from pathlib import Path
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import DecisionTreeRegressor, GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import DataFrame, functions as F
from .config import (CATEGORICAL_COLUMNS, LAG_COLUMNS, MODELS_DIR, NUMERIC_COLUMNS, RESULTS_DIR,
                     SEED, TARGET, TIME_COLUMNS, VALIDATION_FRACTION_OF_TRAIN)
from .evaluation import regression_metrics, save_json

LOGGER = logging.getLogger(__name__)

def chronological_split(data: DataFrame, test_fraction: float) -> tuple[DataFrame, DataFrame, str]:
    """Sépare passé/futur à un quantile temporel; ne fait jamais de randomSplit."""
    cutoff = data.select(F.percentile_approx(F.col("event_time").cast("long"), 1 - test_fraction, 10_000)
                         .alias("cutoff")).first()["cutoff"]
    train = data.filter(F.col("event_time").cast("long") < cutoff)
    test = data.filter(F.col("event_time").cast("long") >= cutoff)
    return train, test, str(cutoff)

def _pipeline(estimator, numeric: list[str]) -> Pipeline:
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CATEGORICAL_COLUMNS]
    encoder = OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAL_COLUMNS],
                            outputCols=[f"{c}_ohe" for c in CATEGORICAL_COLUMNS], handleInvalid="keep")
    assembler = VectorAssembler(inputCols=numeric + [f"{c}_ohe" for c in CATEGORICAL_COLUMNS],
                                outputCol="raw_features", handleInvalid="skip")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True)
    return Pipeline(stages=indexers + [encoder, assembler, scaler, estimator])

def _estimators() -> dict:
    """Configurations compactes testées sur validation chronologique."""
    return {
        "linear_regression": LinearRegression(featuresCol="features", labelCol=TARGET, maxIter=100, regParam=0.1, elasticNetParam=0.0),
        "decision_tree": DecisionTreeRegressor(featuresCol="features", labelCol=TARGET, maxDepth=8, minInstancesPerNode=20, seed=SEED),
        "random_forest": RandomForestRegressor(featuresCol="features", labelCol=TARGET, numTrees=40, maxDepth=10, minInstancesPerNode=10, seed=SEED),
        "gbt": GBTRegressor(featuresCol="features", labelCol=TARGET, maxIter=40, maxDepth=5, stepSize=0.08, seed=SEED),
    }

def _baseline_metrics(train: DataFrame, validation: DataFrame) -> dict:
    mean = train.agg(F.avg(TARGET).alias("mean")).first()["mean"]
    mean_prediction = validation.withColumn("prediction", F.lit(mean))
    results = {"mean_baseline": regression_metrics(mean_prediction)}
    if "lag_168h" in validation.columns:
        seasonal = validation.dropna(subset=["lag_168h"]).withColumn("prediction", F.col("lag_168h"))
        if seasonal.limit(1).count():
            results["seasonal_naive_lag_168h"] = regression_metrics(seasonal)
    return results

def train_regressors(data: DataFrame, include_lags: bool, test_fraction: float = 0.20) -> dict:
    """Sélectionne un modèle par validation chronologique puis l'évalue sur futur tenu à l'écart."""
    numeric = NUMERIC_COLUMNS + TIME_COLUMNS + (LAG_COLUMNS if include_lags else [])
    usable = data.dropna(subset=numeric)
    development, test, cutoff = chronological_split(usable, test_fraction)
    train, validation, _ = chronological_split(development, VALIDATION_FRACTION_OF_TRAIN)
    results = _baseline_metrics(train, validation)
    fitted = {}
    for name, estimator in _estimators().items():
        LOGGER.info("Entraînement régression %s (lags=%s)", name, include_lags)
        model = _pipeline(estimator, numeric).fit(train)
        metrics = regression_metrics(model.transform(validation))
        results[name] = metrics
        fitted[name] = model
    best_name = min(fitted, key=lambda name: results[name]["rmse"])
    # Refit sur tout l'historique de développement, sans toucher au test.
    best_model = _pipeline(_estimators()[best_name], numeric).fit(development)
    test_metrics = regression_metrics(best_model.transform(test))
    variant = "with_lags" if include_lags else "streaming_no_lags"
    model_path = MODELS_DIR / "regression" / variant
    best_model.write().overwrite().save(str(model_path))
    payload = {"variant": variant, "cutoff_unix": cutoff, "best_model": best_name,
               "validation": results, "test": test_metrics,
               "train_rows": development.count(), "test_rows": test.count(),
               "feature_columns": numeric}
    save_json(payload, RESULTS_DIR / f"regression_{variant}.json")
    return payload
