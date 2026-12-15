"""Évaluation réutilisable des modèles Spark ML et persistance des métriques."""
import json
from pathlib import Path
from pyspark.ml.evaluation import RegressionEvaluator, MulticlassClassificationEvaluator
from pyspark.sql import DataFrame, functions as F

def regression_metrics(predictions: DataFrame) -> dict:
    """Calcule RMSE, MAE et R² dans Spark."""
    return {
        "rmse": RegressionEvaluator(labelCol="traffic_volume", predictionCol="prediction", metricName="rmse").evaluate(predictions),
        "mae": RegressionEvaluator(labelCol="traffic_volume", predictionCol="prediction", metricName="mae").evaluate(predictions),
        "r2": RegressionEvaluator(labelCol="traffic_volume", predictionCol="prediction", metricName="r2").evaluate(predictions),
    }

def classification_metrics(predictions: DataFrame) -> dict:
    """Calcule accuracy, F1 et F1 pondéré à partir des prédictions Spark."""
    accuracy = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy").evaluate(predictions)
    f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1").evaluate(predictions)
    return {"accuracy": accuracy, "f1": f1}

def confusion_matrix(predictions: DataFrame) -> list[dict]:
    """Produit une matrice de confusion sérialisable, sans bibliothèque externe."""
    return [row.asDict() for row in predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").collect()]

def save_json(payload: dict, path: Path) -> None:
    """Écrit des résultats reproductibles au format JSON indenté."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
