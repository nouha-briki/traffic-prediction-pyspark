"""Variables calendaires et historiques calculées sans fuite d'information."""
from pyspark.sql import DataFrame, Window, functions as F

def add_calendar_features(data: DataFrame) -> DataFrame:
    """Ajoute des indicateurs dérivés de l'heure d'événement, disponibles à l'inférence."""
    hour = F.hour("event_time")
    month = F.month("event_time")
    day = F.dayofweek("event_time")  # 1=dimanche, 7=samedi dans Spark
    return (data.withColumn("hour", hour)
            .withColumn("day_of_week", day)
            .withColumn("month", month)
            .withColumn("is_weekend", day.isin(1, 7).cast("int"))
            .withColumn("is_holiday", (F.col("holiday") != "None").cast("int"))
            .withColumn("is_rush_hour", ((hour.between(7, 9)) | (hour.between(16, 18))).cast("int"))
            .withColumn("hour_sin", F.sin(F.lit(2.0 * 3.141592653589793) * hour / F.lit(24.0)))
            .withColumn("hour_cos", F.cos(F.lit(2.0 * 3.141592653589793) * hour / F.lit(24.0)))
            .withColumn("month_sin", F.sin(F.lit(2.0 * 3.141592653589793) * month / F.lit(12.0)))
            .withColumn("month_cos", F.cos(F.lit(2.0 * 3.141592653589793) * month / F.lit(12.0))))

def add_lag_features(data: DataFrame) -> DataFrame:
    """Ajoute des lags strictement historiques à partir d'un ordre temporel stable.

    La série UCI peut contenir plusieurs lignes au même horodatage. Un identifiant
    déterministe est donc utilisé uniquement pour départager ces ex-aequo. Toute
    ligne de lag provient d'une ligne placée avant la ligne courante, jamais après.
    Le modèle streaming n'utilise volontairement pas ces colonnes.
    """
    tie_breaker = F.sha2(F.concat_ws("|", *[F.coalesce(F.col(c).cast("string"), F.lit("∅"))
                                        for c in data.columns]), 256)
    ordered = data.withColumn("_tie_breaker", tie_breaker)
    window = Window.orderBy(F.col("event_time"), F.col("_tie_breaker"))
    previous_24 = window.rowsBetween(-24, -1)
    return (ordered.withColumn("lag_1h", F.lag("traffic_volume", 1).over(window).cast("double"))
            .withColumn("lag_24h", F.lag("traffic_volume", 24).over(window).cast("double"))
            .withColumn("lag_168h", F.lag("traffic_volume", 168).over(window).cast("double"))
            .withColumn("rolling_mean_24h", F.avg("traffic_volume").over(previous_24))
            .drop("_tie_breaker"))
