"""Catégorisation des congestions sans utiliser le volume comme variable d'entrée."""
import logging
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, functions as F
from .config import CATEGORICAL_COLUMNS, MODELS_DIR, NUMERIC_COLUMNS, RESULTS_DIR, SEED, TIME_COLUMNS, VALIDATION_FRACTION_OF_TRAIN
from .evaluation import classification_metrics, confusion_matrix, save_json
from .train_regression import chronological_split

LOGGER = logging.getLogger(__name__)

def _pipeline(estimator) -> Pipeline:
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CATEGORICAL_COLUMNS]
    encoder = OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAL_COLUMNS],
                            outputCols=[f"{c}_ohe" for c in CATEGORICAL_COLUMNS], handleInvalid="keep")
    # Exclusion explicite de traffic_volume: il ne sert qu'à construire le label.
    assembler = VectorAssembler(inputCols=NUMERIC_COLUMNS + TIME_COLUMNS + [f"{c}_ohe" for c in CATEGORICAL_COLUMNS],
                                outputCol="features", handleInvalid="skip")
    return Pipeline(stages=indexers + [encoder, assembler, estimator])

def _with_label(data: DataFrame, thresholds: list[float]) -> DataFrame:
    q1, q2, q3 = thresholds
    return data.withColumn("label", F.when(F.col("traffic_volume") <= q1, F.lit(0.0))
                           .when(F.col("traffic_volume") <= q2, F.lit(1.0))
                           .when(F.col("traffic_volume") <= q3, F.lit(2.0))
                           .otherwise(F.lit(3.0)))

def _per_class(predictions: DataFrame) -> list[dict]:
    total = predictions.count()
    output = []
    for cls, name in enumerate(["faible", "modéré", "élevé", "congestionné"]):
        tp = predictions.filter((F.col("label") == cls) & (F.col("prediction") == cls)).count()
        fp = predictions.filter((F.col("label") != cls) & (F.col("prediction") == cls)).count()
        fn = predictions.filter((F.col("label") == cls) & (F.col("prediction") != cls)).count()
        support = predictions.filter(F.col("label") == cls).count()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        output.append({"class": name, "label": cls, "support": support, "precision": precision, "recall": recall, "f1": f1})
    return output

def train_classifiers(data: DataFrame, test_fraction: float = 0.20) -> dict:
    """Ajuste LogisticRegression et RandomForest sur le passé et évalue le futur."""
    base = data.dropna(subset=NUMERIC_COLUMNS + TIME_COLUMNS)
    development, test, cutoff = chronological_split(base, test_fraction)
    train, validation, _ = chronological_split(development, VALIDATION_FRACTION_OF_TRAIN)
    # Les seuils sont appris seulement sur l'historique d'entraînement.
    thresholds = train.approxQuantile("traffic_volume", [0.25, 0.50, 0.75], 0.001)
    train, validation, test = (_with_label(frame, thresholds) for frame in (train, validation, test))
    candidates = {
        "logistic_regression": LogisticRegression(featuresCol="features", labelCol="label", maxIter=100,
                                                    regParam=0.05, elasticNetParam=0.0, family="multinomial"),
        "random_forest": RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=80,
                                                  maxDepth=12, minInstancesPerNode=10, seed=SEED),
    }
    validation_results, fitted = {}, {}
    for name, estimator in candidates.items():
        LOGGER.info("Entraînement classification %s", name)
        model = _pipeline(estimator).fit(train)
        validation_results[name] = classification_metrics(model.transform(validation))
        fitted[name] = model
    best_name = max(fitted, key=lambda name: validation_results[name]["f1"])
    best_model = _pipeline(candidates[best_name]).fit(train.unionByName(validation))
    predictions = best_model.transform(test).cache()
    payload = {"cutoff_unix": cutoff, "thresholds": {"faible_max": thresholds[0], "modere_max": thresholds[1],
               "eleve_max": thresholds[2]}, "best_model": best_name, "validation": validation_results,
               "test": classification_metrics(predictions), "per_class": _per_class(predictions),
               "confusion_matrix": confusion_matrix(predictions), "test_rows": predictions.count()}
    best_model.write().overwrite().save(str(MODELS_DIR / "classification" / "best"))
    save_json(payload, RESULTS_DIR / "classification.json")
    return payload
