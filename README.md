# Prédiction du trafic urbain avec PySpark

Prédiction du volume de trafic horaire sur l'autoroute **I-94** (Minneapolis – St Paul) et détection du niveau de congestion, avec **PySpark**, **Spark MLlib**, **Spark Structured Streaming** et une interface **Streamlit**.

## Problématique

> Comment prévoir le volume de trafic et catégoriser la congestion à partir de données historiques (météo, calendrier), tout en traitant les nouvelles observations en continu ?

## Dataset

| Élément | Valeur |
|---|---|
| Source | UCI — *Metro Interstate Traffic Volume* (ID 492) |
| Observations | 48 177 lignes horaires après contrôle qualité |
| Période | octobre 2012 → septembre 2018 |
| Variables | jour férié, température, pluie, neige, nuages, météo, date/heure |
| Cible | `traffic_volume` (véhicules / heure) |

## Architecture globale

```mermaid
flowchart LR
    A[(CSV UCI<br/>48 177 lignes)] --> B[Chargement Spark<br/>schéma explicite]
    B --> C[Nettoyage<br/>doublons, NA, bornes]
    C --> D[Feature engineering<br/>calendrier + lags]
    D --> E[Split chronologique<br/>80 % / 20 %]
    E --> F[Spark MLlib<br/>régression + classification]
    F --> G[(Modèles<br/>sauvegardés)]
    E --> H[Simulation de flux<br/>41 fichiers CSV]
    H --> I[Structured Streaming]
    G --> I
    I --> J[(Prédictions JSON<br/>+ fenêtres 1 h)]
    G --> K[Interface Streamlit]
    J --> K
```

## Pipeline batch (Spark)

```mermaid
flowchart TB
    subgraph Prétraitement
        P1[dropDuplicates] --> P2[dropna] --> P3[filtre valeurs impossibles<br/>temp, pluie, neige, nuages]
    end
    subgraph Features
        F1[heure, jour, mois, week-end,<br/>férié, heure de pointe]
        F2[sin/cos heure et mois]
        F3[lags 1h, 24h, 168h<br/>moyenne glissante 24h<br/>via Window Spark]
    end
    subgraph "Pipeline MLlib"
        M1[StringIndexer] --> M2[OneHotEncoder] --> M3[VectorAssembler] --> M4[StandardScaler] --> M5[Modèle]
    end
    Prétraitement --> Features --> M1
```

- **Nettoyage** (`src/preprocessing.py`) : même fonction pour le batch et le streaming.
- **Features** (`src/features.py`) : les lags utilisent uniquement le passé, il n'y a donc aucune fuite de données.
- **Découpage chronologique** : jamais aléatoire, car ce sont des séries temporelles.
- **Modèles comparés** : régression linéaire, arbre de décision, Random Forest, GBT.

## Deux tâches, deux variantes

```mermaid
flowchart LR
    X[Features] --> R1[Régression AVEC lags<br/>précision maximale]
    X --> R2[Régression SANS lags<br/>utilisable en temps réel]
    X --> C1[Classification 4 classes<br/>faible / modéré / élevé / congestionné]
```

Les seuils de congestion **1150 / 3303 / 4906** sont les quartiles du volume, calculés **uniquement sur le train**.

## Streaming temps réel

```mermaid
sequenceDiagram
    participant F as data/stream_input/*.csv
    participant S as Spark readStream
    participant M as Modèles sauvegardés
    participant O as Sorties
    F->>S: 1 fichier par micro-batch (maxFilesPerTrigger=1)
    S->>S: nettoyage + features calendrier
    S->>M: régression (volume) puis classification (congestion)
    M->>O: JSON + checkpoint (tolérance aux pannes)
    M->>O: agrégation fenêtre 1 h, watermark 2 h
```

## Résultats

| Tâche | Meilleur modèle | Métriques (test) |
|---|---|---|
| Régression avec lags | Random Forest | RMSE **282.51**, MAE 179.27, R² **0.9794** |
| Régression sans lags | Random Forest | RMSE 527.40, MAE 297.20, R² **0.9281** |
| Classification | Random Forest | Accuracy **85.86 %**, F1 85.89 % |

Le streaming a été validé sur **41 fichiers**.

## Structure du projet

```
├── app.py                  # interface Streamlit
├── src/
│   ├── config.py           # chemins et paramètres
│   ├── data_loader.py      # SparkSession + schéma
│   ├── preprocessing.py    # nettoyage
│   ├── features.py         # features calendrier et lags
│   ├── eda.py              # exploration + figures
│   ├── train_regression.py
│   ├── train_classification.py
│   ├── simulate_stream.py  # découpage en fichiers de flux
│   ├── streaming_app.py    # Structured Streaming
│   └── run_pipeline.py     # point d'entrée batch
├── scripts/run_all.ps1     # exécution complète
├── tests/                  # tests pytest
├── reports/                # rapport, figures, résultats JSON
└── tools/hadoop/           # binaires Hadoop pour Windows
```

## Installation

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Java 11 est recommandé. Les binaires Hadoop pour Windows sont fournis dans `tools/hadoop`.

## Exécution

```powershell
.\scripts\run_all.ps1                       # pipeline batch + streaming
.\.venv311\Scripts\streamlit run app.py     # interface
python -m pytest -q                         # tests
```

## Interface

| Onglet | Contenu |
|---|---|
| Prédire | prédiction interactive avec les modèles Spark sauvegardés |
| Résultats des modèles | métriques test et comparaison des modèles |
| Streaming | volume réel vs prédit, répartition des classes |
| Exploration | figures d'analyse (heure, jour, mois, météo, corrélations) |

## Auteurs

Nouha Briki et Nouha Benkhelil
