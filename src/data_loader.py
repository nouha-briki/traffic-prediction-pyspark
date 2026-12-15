"""Chargement, contrôle de qualité et écriture des données officielles UCI."""
import os
import shutil
from pathlib import Path
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType
from .config import DATA_RAW, DATETIME_FORMAT, PROJECT_ROOT

TRAFFIC_SCHEMA = StructType([
    StructField("holiday", StringType(), True),
    StructField("temp", DoubleType(), True),
    StructField("rain_1h", DoubleType(), True),
    StructField("snow_1h", DoubleType(), True),
    StructField("clouds_all", IntegerType(), True),
    StructField("weather_main", StringType(), True),
    StructField("weather_description", StringType(), True),
    StructField("date_time", StringType(), True),
    StructField("traffic_volume", IntegerType(), True),
])

def build_spark(app_name: str = "traffic-pyspark") -> SparkSession:
    """Construit une session locale Spark avec UI désactivée, adaptée à un poste étudiant."""
    project_python = PROJECT_ROOT / ".venv311" / "Scripts" / "python.exe"
    if project_python.exists():
        os.environ["PYSPARK_PYTHON"] = str(project_python)
        os.environ["PYSPARK_DRIVER_PYTHON"] = str(project_python)
    adoptium_jdk11 = Path(r"C:\Program Files\Eclipse Adoptium\jdk-11.0.33.10001-hotspot")
    if adoptium_jdk11.joinpath("bin", "java.exe").exists():
        os.environ["JAVA_HOME"] = str(adoptium_jdk11)
        os.environ["Path"] = str(adoptium_jdk11 / "bin") + os.pathsep + os.environ.get("Path", "")
    java_executable = shutil.which("java")
    if java_executable and not os.environ.get("JAVA_HOME"):
        java_bin = Path(java_executable).parent
        os.environ["JAVA_HOME"] = str(java_bin.parent)
    if not os.environ.get("JAVA_HOME"):
        microsoft_jdks = Path("C:/Program Files/Microsoft")
        candidates = sorted(microsoft_jdks.glob("jdk-*/bin/java.exe"), reverse=True)
        if candidates:
            os.environ["JAVA_HOME"] = str(candidates[0].parent.parent)
    hadoop_home = PROJECT_ROOT / "tools" / "hadoop"
    if (hadoop_home / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = str(hadoop_home)
        os.environ["Path"] = str(hadoop_home / "bin") + os.pathsep + os.environ.get("Path", "")
    return (SparkSession.builder.appName(app_name).master("local[*]")
            .config("spark.sql.session.timeZone", "America/Chicago")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.hadoop.hadoop.native.lib", "false")
            .config("spark.hadoop.io.native.lib.available", "false")
            .config("spark.ui.enabled", "true").config("spark.ui.port", "4040").getOrCreate())

def load_traffic_data(spark: SparkSession, path: Path = DATA_RAW) -> DataFrame:
    """Lit le CSV UCI au moyen d'un schéma explicite puis convertit l'horodatage."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset absent: {path}. Téléchargez le fichier UCI officiel dans data/raw/.")
    data = spark.read.option("header", True).schema(TRAFFIC_SCHEMA).csv(str(path))
    return data.withColumn("event_time", F.to_timestamp("date_time", DATETIME_FORMAT))

def quality_profile(data: DataFrame) -> dict:
    """Retourne les contrôles qualité nécessaires au rapport sans collecter les données brutes."""
    missing = data.select([
        F.sum(F.col(c).isNull().cast("int")).alias(c) for c in data.columns
    ]).first().asDict()
    period = data.agg(F.min("event_time").alias("start"), F.max("event_time").alias("end")).first()
    return {
        "rows": data.count(),
        "columns": len(data.columns),
        "missing": missing,
        "exact_duplicates": data.count() - data.dropDuplicates().count(),
        "period_start": str(period["start"]),
        "period_end": str(period["end"]),
    }
