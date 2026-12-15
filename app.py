"""Interface Streamlit : résultats, prédictions streaming et prédiction interactive.

Lancement : .\\.venv311\\Scripts\\streamlit run app.py
"""
import base64
import json
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.config import DATA_RAW, FIGURES_DIR, MODELS_DIR, RESULTS_DIR

CLASSES = ["faible", "modéré", "élevé", "congestionné"]
CLASS_COLORS = ["#22C55E", "#EAB308", "#F97316", "#EF4444"]
CLASS_ICONS = ["🟢", "🟡", "🟠", "🔴"]
MODEL_NAMES = {"linear_regression": "Régression linéaire", "decision_tree": "Arbre de décision",
               "random_forest": "Random Forest", "gbt": "Gradient Boosted Trees",
               "logistic_regression": "Régression logistique",
               "mean_baseline": "Baseline (moyenne)", "seasonal_naive_lag_168h": "Baseline (semaine -1)"}
FIG_TITLES = {"traffic_by_hour": "Trafic par heure", "traffic_by_day": "Trafic par jour",
              "traffic_by_month": "Trafic par mois", "traffic_by_weather": "Trafic par météo",
              "traffic_distribution": "Distribution du volume", "correlations": "Corrélations"}

st.set_page_config(page_title="Trafic I-94 · PySpark", page_icon="🚦", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1300px;}
.hero {position: relative; border-radius: 18px; overflow: hidden; margin-bottom: 1.2rem;
       box-shadow: 0 10px 30px rgba(0,0,0,.35);}
.hero img {width: 100%; height: 200px; object-fit: cover; display: block;}
.hero-text {position: absolute; top: 0; left: 0; height: 100%; display: flex; flex-direction: column;
            justify-content: center; padding: 0 2.2rem;}
.hero-text h1 {color: #fff; font-size: 2.1rem; margin: 0; font-weight: 800; letter-spacing: -.5px;}
.hero-text p {color: #C7D2FE; margin: .4rem 0 .8rem; font-size: 1.02rem;}
.chip {display: inline-block; background: rgba(255,255,255,.12); color: #E0E7FF; border: 1px solid rgba(255,255,255,.2);
       border-radius: 999px; padding: 2px 12px; margin-right: 6px; font-size: .8rem;}
.card {background: #131C2E; border: 1px solid #1F2A44; border-radius: 14px; padding: 1.1rem 1.3rem; height: 100%;}
.card .label {color: #94A3B8; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em;}
.card .value {color: #F8FAFC; font-size: 1.9rem; font-weight: 800; margin-top: .2rem;}
.card .sub {color: #64748B; font-size: .85rem;}
.result {border-radius: 16px; padding: 1.4rem 1.6rem; color: #fff;}
.result .value {font-size: 2.6rem; font-weight: 800;}
.badge {display: inline-block; border-radius: 999px; padding: 6px 16px; font-weight: 700; color: #0B1220;}
.section {font-size: 1.15rem; font-weight: 700; margin: 1.2rem 0 .6rem; color: #E2E8F0;}
div[data-testid="stTabs"] button {font-size: 1rem; padding: .6rem 1.1rem;}
div[data-testid="stTabs"] button[aria-selected="true"] {color: #60A5FA;}
</style>
""", unsafe_allow_html=True)


def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def card(col, label, value, sub=""):
    col.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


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


# ---------- En-tête ----------
hero = base64.b64encode((Path(__file__).parent / "assets" / "hero.svg").read_bytes()).decode()
st.markdown(f"""
<div class="hero">
  <img src="data:image/svg+xml;base64,{hero}" alt="Illustration autoroute et ville"/>
  <div class="hero-text">
    <h1>🚦 Prédiction du trafic I-94</h1>
    <p>Volume horaire et niveau de congestion · Big Data avec Apache Spark</p>
    <div><span class="chip">PySpark</span><span class="chip">Spark MLlib</span>
    <span class="chip">Structured Streaming</span><span class="chip">48 177 observations</span></div>
  </div>
</div>""", unsafe_allow_html=True)

reg_lags = load_json("regression_with_lags.json")
reg_stream = load_json("regression_streaming_no_lags.json")
cls_res = load_json("classification.json")

k1, k2, k3, k4 = st.columns(4)
card(k1, "Observations", "48 177", "oct. 2012 → sept. 2018")
if reg_lags:
    card(k2, "R² avec lags", f"{reg_lags['test']['r2']:.3f}", f"RMSE {reg_lags['test']['rmse']:.0f} véh/h")
if reg_stream:
    card(k3, "R² temps réel", f"{reg_stream['test']['r2']:.3f}", "modèle sans lags (streaming)")
if cls_res:
    card(k4, "Accuracy congestion", f"{cls_res['test']['accuracy']:.1%}", "4 classes · Random Forest")

with st.sidebar:
    st.markdown("### 🧭 Pipeline Big Data")
    st.markdown("""
1. **Ingestion** : Spark, schéma explicite
2. **Nettoyage** : doublons, NA, bornes
3. **Features** : calendrier, sin/cos, lags (Window)
4. **MLlib** : Indexer → OHE → Assembler → Scaler → modèle
5. **Split chronologique** 80/20
6. **Streaming** : 41 fichiers, fenêtre 1 h, watermark 2 h
""")
    st.markdown("### 🎨 Niveaux de congestion")
    if cls_res:
        t = cls_res["thresholds"]
        bounds = [f"< {t['faible_max']:.0f}", f"{t['faible_max']:.0f} – {t['modere_max']:.0f}",
                  f"{t['modere_max']:.0f} – {t['eleve_max']:.0f}", f"> {t['eleve_max']:.0f}"]
        for icon, name, b in zip(CLASS_ICONS, CLASSES, bounds):
            st.markdown(f"{icon} **{name.capitalize()}** · {b} véh/h")

tab_pred, tab_results, tab_stream, tab_eda = st.tabs(
    ["🔮 Prédire", "📊 Résultats des modèles", "⚡ Streaming", "🔍 Exploration"])

# ---------- Prédiction ----------
with tab_pred:
    holidays, weather = categories()
    left, right = st.columns([3, 2], gap="large")
    with left:
        section("📅 Quand ?")
        c1, c2, c3 = st.columns(3)
        date = c1.date_input("Date", datetime(2018, 6, 15))
        hour = c2.slider("Heure", 0, 23, 8)
        holiday = c3.selectbox("Jour férié", holidays, index=holidays.index("None"))
        section("🌦️ Quelle météo ?")
        c1, c2, c3 = st.columns(3)
        weather_main = c1.selectbox("Météo", list(weather), index=list(weather).index("Clear"))
        weather_desc = c2.selectbox("Description", weather[weather_main])
        temp_c = c3.number_input("Température (°C)", -40.0, 50.0, 20.0)
        c1, c2, c3 = st.columns(3)
        rain = c1.number_input("Pluie 1h (mm)", 0.0, 100.0, 0.0)
        snow = c2.number_input("Neige 1h (mm)", 0.0, 10.0, 0.0)
        clouds = c3.slider("Nuages (%)", 0, 100, 20)
        go = st.button("🚀 Lancer la prédiction", type="primary", width="stretch")
    with right:
        section("🎯 Résultat")
        if go:
            row = {"holiday": holiday, "temp": temp_c + 273.15, "rain_1h": rain, "snow_1h": snow,
                   "clouds_all": clouds, "weather_main": weather_main, "weather_description": weather_desc,
                   "date_time": f"{date:%Y-%m-%d} {hour:02d}:00:00", "traffic_volume": 0}
            with st.spinner("Calcul avec Spark (le premier appel démarre la JVM)…"):
                volume, label = predict(row)
            if volume is None:
                st.error("Entrée rejetée par le nettoyage (valeurs hors bornes).")
            else:
                color = CLASS_COLORS[label]
                st.markdown(f"""
<div class="result" style="background: linear-gradient(135deg, {color}33, #131C2E); border: 1px solid {color}88;">
  <div class="label" style="color:#CBD5E1">Volume prédit</div>
  <div class="value">{volume:,.0f} <span style="font-size:1rem;font-weight:400">véhicules / heure</span></div>
  <div style="margin-top:.6rem"><span class="badge" style="background:{color}">{CLASS_ICONS[label]} {CLASSES[label].capitalize()}</span></div>
  <div style="color:#94A3B8;margin-top:.8rem;font-size:.9rem">{date:%A %d %B %Y} · {hour:02d}h00 · {weather_desc}</div>
</div>""", unsafe_allow_html=True)
                st.progress(min(volume / 7300, 1.0), text="Charge par rapport au maximum observé (~7 300 véh/h)")
        else:
            st.markdown('<div class="card"><div class="sub">Choisis une date, une heure et une météo, '
                        'puis clique sur <b>Lancer la prédiction</b>. Les modèles Spark sauvegardés '
                        'calculent le volume et le niveau de congestion.</div></div>', unsafe_allow_html=True)

# ---------- Résultats ----------
with tab_results:
    for res, title in [(reg_lags, "📈 Régression avec lags"), (reg_stream, "⚡ Régression sans lags (streaming)")]:
        if not res:
            continue
        section(f"{title} · meilleur : {MODEL_NAMES.get(res['best_model'], res['best_model'])}")
        t = res["test"]
        a, b, c = st.columns(3)
        card(a, "RMSE test", f"{t['rmse']:.1f}", "véhicules / heure")
        card(b, "MAE test", f"{t['mae']:.1f}", "véhicules / heure")
        card(c, "R² test", f"{t['r2']:.4f}", "variance expliquée")
        val = pd.DataFrame(res["validation"]).T.reset_index(names="modèle")
        val["modèle"] = val["modèle"].map(lambda m: MODEL_NAMES.get(m, m))
        if "rmse" in val:
            chart = alt.Chart(val).mark_bar(cornerRadiusEnd=6).encode(
                x=alt.X("rmse:Q", title="RMSE validation (plus bas = meilleur)"),
                y=alt.Y("modèle:N", sort="x", title=None),
                color=alt.condition(alt.datum["modèle"] == MODEL_NAMES.get(res["best_model"]),
                                    alt.value("#3B82F6"), alt.value("#334155")),
                tooltip=list(val.columns)).properties(height=40 * len(val) + 20)
            st.altair_chart(chart, width="stretch")
    if cls_res:
        section(f"🚦 Classification · meilleur : {MODEL_NAMES.get(cls_res['best_model'], cls_res['best_model'])}")
        a, b = st.columns(2)
        card(a, "Accuracy test", f"{cls_res['test']['accuracy']:.2%}")
        card(b, "F1 test", f"{cls_res['test']['f1']:.2%}")
        st.dataframe(pd.DataFrame(cls_res["per_class"]), width="stretch", hide_index=True)

# ---------- Streaming ----------
with tab_stream:
    files = sorted((RESULTS_DIR / "stream_predictions").glob("part-*.json"))
    if not files:
        st.info("Aucune prédiction streaming. Lancez `python -m src.streaming_app --once`.")
    else:
        df = pd.concat(pd.read_json(f, lines=True) for f in files if f.stat().st_size)
        df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
        df = df.sort_values("event_time")
        df["classe"] = df["predicted_congestion_class"].astype(int).map(dict(enumerate(CLASSES)))
        a, b, c = st.columns(3)
        card(a, "Événements traités", f"{len(df):,}".replace(",", " "), "lignes reçues en flux")
        card(b, "Fichiers du flux", f"{len(files)}", "micro-batches Spark")
        card(c, "Erreur moyenne", f"{(df['traffic_volume'] - df['predicted_volume']).abs().mean():.0f}",
             "véhicules / heure")
        section("📉 Volume réel vs prédit")
        days = st.slider("Période affichée (jours)", 1, 60, 7)
        recent = df[df["event_time"] >= df["event_time"].max() - pd.Timedelta(days=days)]
        long = recent.melt("event_time", ["traffic_volume", "predicted_volume"], "série", "volume")
        long["série"] = long["série"].map({"traffic_volume": "Réel", "predicted_volume": "Prédit"})
        st.altair_chart(alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=alt.X("event_time:T", title=None), y=alt.Y("volume:Q", title="véhicules / heure"),
            color=alt.Color("série:N", scale=alt.Scale(range=["#60A5FA", "#F472B6"]), title=None),
            tooltip=["event_time:T", "série:N", alt.Tooltip("volume:Q", format=",.0f")]
        ).properties(height=340).interactive(), width="stretch")
        section("🚦 Répartition des niveaux de congestion")
        counts = df["classe"].value_counts().reindex(CLASSES, fill_value=0).reset_index()
        counts.columns = ["classe", "n"]
        st.altair_chart(alt.Chart(counts).mark_arc(innerRadius=70).encode(
            theta="n:Q", color=alt.Color("classe:N", sort=CLASSES,
                                         scale=alt.Scale(domain=CLASSES, range=CLASS_COLORS), title=None),
            tooltip=["classe", "n"]).properties(height=300), width="stretch")
        with st.expander("Voir les données brutes du flux"):
            st.dataframe(df, width="stretch", hide_index=True)

# ---------- Exploration ----------
with tab_eda:
    figs = sorted(FIGURES_DIR.glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2, gap="large")
        for col, fig in zip(cols, figs[i:i + 2]):
            with col.container(border=True):
                st.markdown(f"**{FIG_TITLES.get(fig.stem, fig.stem)}**")
                st.image(str(fig), width="stretch")
