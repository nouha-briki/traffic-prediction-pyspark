"""Interface Streamlit : résultats, prédictions streaming et prédiction interactive.

Lancement : .\\.venv311\\Scripts\\streamlit run app.py
"""
import json
from datetime import datetime

import pandas as pd
import streamlit as st

from src.config import DATA_RAW, FIGURES_DIR, MODELS_DIR, RESULTS_DIR

CLASSES = ["faible", "modéré", "élevé", "congestionné"]

st.set_page_config(page_title="Prédiction du trafic I-94", layout="wide")
st.title("Prédiction du trafic urbain I-94")


def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_resource
def spark_and_models():
    from pyspark.ml import PipelineModel
    from src.data_loader import build_spark
    spark = build_spark("traffic-ui")
    return (spark, PipelineModel.load(str(MODELS_DIR / "regression" / "streaming_no_lags")),
            PipelineModel.load(str(MODELS_DIR / "classification" / "best")))


@st.cache_data
def categories():
    raw = pd.read_csv(DATA_RAW, usecols=["holiday", "weather_main", "weather_description"],
                      keep_default_na=False)
    weather = raw.groupby("weather_main")["weather_description"].unique().to_dict()
    return sorted(raw["holiday"].unique()), {k: sorted(v) for k, v in weather.items()}


def predict(row: dict):
    from src.data_loader import TRAFFIC_SCHEMA
    from src.features import add_calendar_features
    from src.preprocessing import clean_traffic_data
    from pyspark.sql import functions as F
    spark, reg, cls = spark_and_models()
    df = spark.createDataFrame([row], schema=TRAFFIC_SCHEMA)
    df = df.withColumn("event_time", F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss"))
    prepared = add_calendar_features(clean_traffic_data(df))
    out = reg.transform(prepared).select(*prepared.columns, F.col("prediction").alias("predicted_volume"))
    out = cls.transform(out).select("predicted_volume", "prediction").first()
    return (None, None) if out is None else (out["predicted_volume"], int(out["prediction"]))


tab_pred, tab_results, tab_stream, tab_eda = st.tabs(
    ["Prédire", "Résultats des modèles", "Streaming", "Exploration"])

with tab_pred:
    holidays, weather = categories()
    c1, c2, c3 = st.columns(3)
    date = c1.date_input("Date", datetime(2018, 6, 15))
    hour = c1.slider("Heure", 0, 23, 8)
    holiday = c1.selectbox("Jour férié", holidays, index=holidays.index("None"))
    weather_main = c2.selectbox("Météo", list(weather), index=list(weather).index("Clear"))
    weather_desc = c2.selectbox("Description", weather[weather_main])
    temp_c = c2.number_input("Température (°C)", -40.0, 50.0, 20.0)
    rain = c3.number_input("Pluie 1h (mm)", 0.0, 100.0, 0.0)
    snow = c3.number_input("Neige 1h (mm)", 0.0, 10.0, 0.0)
    clouds = c3.slider("Nuages (%)", 0, 100, 20)
    if st.button("Prédire", type="primary"):
        row = {"holiday": holiday, "temp": temp_c + 273.15, "rain_1h": rain, "snow_1h": snow,
               "clouds_all": clouds, "weather_main": weather_main, "weather_description": weather_desc,
               "date_time": f"{date:%Y-%m-%d} {hour:02d}:00:00", "traffic_volume": 0}
        with st.spinner("Calcul avec Spark (le premier appel démarre la JVM)…"):
            volume, label = predict(row)
        if volume is None:
            st.error("Entrée rejetée par le nettoyage (valeurs hors bornes).")
        else:
            m1, m2 = st.columns(2)
            m1.metric("Volume prédit (véhicules/h)", f"{volume:,.0f}")
            m2.metric("Niveau de congestion", CLASSES[label])

with tab_results:
    for name, title in [("regression_with_lags.json", "Régression avec lags"),
                        ("regression_streaming_no_lags.json", "Régression sans lags (streaming)")]:
        res = load_json(name)
        if not res:
            continue
        st.subheader(f"{title} — meilleur : {res['best_model']}")
        t = res["test"]
        a, b, c = st.columns(3)
        a.metric("RMSE test", f"{t['rmse']:.1f}"); b.metric("MAE test", f"{t['mae']:.1f}"); c.metric("R² test", f"{t['r2']:.4f}")
        st.dataframe(pd.DataFrame(res["validation"]).T.style.format("{:.3f}"), use_container_width=True)
    cls = load_json("classification.json")
    if cls:
        st.subheader(f"Classification — meilleur : {cls['best_model']}")
        a, b = st.columns(2)
        a.metric("Accuracy test", f"{cls['test']['accuracy']:.2%}"); b.metric("F1 test", f"{cls['test']['f1']:.2%}")
        st.write("Seuils :", cls["thresholds"])
        st.dataframe(pd.DataFrame(cls["per_class"]), use_container_width=True)

with tab_stream:
    files = sorted((RESULTS_DIR / "stream_predictions").glob("part-*.json"))
    if not files:
        st.info("Aucune prédiction streaming. Lancez `python -m src.streaming_app --once`.")
    else:
        df = pd.concat(pd.read_json(f, lines=True) for f in files if f.stat().st_size)
        df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
        df = df.sort_values("event_time")
        df["classe"] = df["predicted_congestion_class"].astype(int).map(dict(enumerate(CLASSES)))
        st.line_chart(df.set_index("event_time")[["traffic_volume", "predicted_volume"]])
        st.bar_chart(df["classe"].value_counts())
        st.dataframe(df, use_container_width=True)

with tab_eda:
    figs = sorted(FIGURES_DIR.glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, fig in zip(cols, figs[i:i + 2]):
            col.image(str(fig), caption=fig.stem)
